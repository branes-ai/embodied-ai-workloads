// vkpeak: measures a Vulkan GPU's peak FP32 FMA throughput, for the XUE efficiency
// of a GPU whose ALU count is not published (the Adreno 623).
//
// It dispatches fma.comp (ACC independent vec4 FMA chains per invocation, ITERS
// steps each) over many workgroups, times each dispatch with GPU timestamps, and
// reports the best throughput over the variants (ACC 4, 8, 16, 32; workgroup 64, 128,
// 256), counting an FMA as two flops. It also prints the GPU clock it can read
// (a devfreq cur_freq) after each variant, and with the peak the clock read after the
// variant that reached it, so the measured peak can be tied to a clock.
//
//   vkpeak [--device N] [--seconds S]
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <glob.h>
#include <stdexcept>
#include <string>
#include <vector>

#define VK(x)                                                                            \
    do {                                                                                 \
        VkResult r_ = (x);                                                               \
        if (r_ != VK_SUCCESS) throw std::runtime_error(std::string(#x) + " failed: " +  \
                                                       std::to_string(r_));             \
    } while (0)

static std::vector<uint32_t> read_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot read " + path);
    const auto n = static_cast<size_t>(f.tellg());
    std::vector<uint32_t> words(n / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(n));
    return words;
}

// The GPU clocks that devfreq reports, in MHz ("name: cur (max)"), if any.
static std::string gpu_clocks() {
    std::string out;
    glob_t g{};
    if (glob("/sys/class/devfreq/*", 0, nullptr, &g) == 0) {
        for (size_t i = 0; i < g.gl_pathc; ++i) {
            std::string dir = g.gl_pathv[i];
            if (dir.find("gpu") == std::string::npos && dir.find("kgsl") == std::string::npos)
                continue;
            std::ifstream cur(dir + "/cur_freq"), mx(dir + "/max_freq");
            double c = 0, m = 0;
            if (cur >> c) {
                mx >> m;
                char buf[256];
                std::snprintf(buf, sizeof buf, "%s%s: %.0f MHz (max %.0f)", out.empty() ? "" : "; ",
                              dir.substr(dir.rfind('/') + 1).c_str(), c / 1e6, m / 1e6);
                out += buf;
            }
        }
        globfree(&g);
    }
    return out.empty() ? "not readable" : out;
}

int main(int argc, char** argv) {
    int device_index = 0;
    double seconds = 0.5;   // per variant, at least
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device_index = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = std::atof(argv[++i]);
        else {
            std::fprintf(stderr, "usage: vkpeak [--device N] [--seconds S]\n");
            return 2;
        }
    }
    try {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "vkpeak";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance instance;
        VK(vkCreateInstance(&ici, nullptr, &instance));

        uint32_t ndev = 0;
        VK(vkEnumeratePhysicalDevices(instance, &ndev, nullptr));
        std::vector<VkPhysicalDevice> devs(ndev);
        VK(vkEnumeratePhysicalDevices(instance, &ndev, devs.data()));
        if (device_index < 0 || static_cast<uint32_t>(device_index) >= ndev)
            throw std::runtime_error("no Vulkan device " + std::to_string(device_index));
        VkPhysicalDevice pd = devs[static_cast<size_t>(device_index)];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
        uint32_t family = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i)
            if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits > 0) {
                family = i;
                break;
            }
        if (family == UINT32_MAX) throw std::runtime_error("no compute queue with timestamps");

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VkDevice dev;
        VK(vkCreateDevice(pd, &dci, nullptr, &dev));
        VkQueue queue;
        vkGetDeviceQueue(dev, family, 0, &queue);

        // Enough workgroups to fill any GPU this is meant for, many times over.
        const uint32_t groups = 4096, max_local = 256;
        const VkDeviceSize bytes = VkDeviceSize(groups) * max_local * 16;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VkBuffer buf;
        VK(vkCreateBuffer(dev, &bci, nullptr, &buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, buf, &req);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        uint32_t mtype = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((req.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                mtype = i;
                break;
            }
        if (mtype == UINT32_MAX) throw std::runtime_error("no device-local memory");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mtype;
        VkDeviceMemory mem;
        VK(vkAllocateMemory(dev, &mai, nullptr, &mem));
        VK(vkBindBufferMemory(dev, buf, mem, 0));

        VkDescriptorSetLayoutBinding b{};
        b.binding = 0;
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.bindingCount = 1;
        dlci.pBindings = &b;
        VkDescriptorSetLayout dsl;
        VK(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout pl;
        VK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        VkDescriptorPool pool;
        VK(vkCreateDescriptorPool(dev, &dpci, nullptr, &pool));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds;
        VK(vkAllocateDescriptorSets(dev, &dsai, &ds));
        VkDescriptorBufferInfo dbi{buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = family;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool cpool;
        VK(vkCreateCommandPool(dev, &cpci, nullptr, &cpool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cpool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb;
        VK(vkAllocateCommandBuffers(dev, &cbai, &cb));
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2;
        VkQueryPool qp;
        VK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence;
        VK(vkCreateFence(dev, &fci, nullptr, &fence));

        std::printf("device: %s (Vulkan %u.%u, driver 0x%x), timestamp period %.3f ns\n",
                    props.deviceName, VK_VERSION_MAJOR(props.apiVersion),
                    VK_VERSION_MINOR(props.apiVersion), props.driverVersion,
                    props.limits.timestampPeriod);

        const int iters = 1024;
        double best = 0;
        std::string best_what, best_clock;
        for (int acc : {4, 8, 16, 32}) {
            const auto words = read_spv(std::string(VKPEAK_SPV_DIR) + "/fma" + std::to_string(acc) + ".spv");
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = words.size() * 4;
            smci.pCode = words.data();
            VkShaderModule sm;
            VK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
            for (uint32_t local : {64u, 128u, 256u}) {
                if (local > props.limits.maxComputeWorkGroupSize[0] ||
                    local > props.limits.maxComputeWorkGroupInvocations)
                    continue;
                const int32_t spec[2] = {static_cast<int32_t>(local), iters};
                VkSpecializationMapEntry me[2] = {{0, 0, 4}, {1, 4, 4}};
                VkSpecializationInfo si{2, me, sizeof spec, spec};
                VkComputePipelineCreateInfo cci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                cci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                cci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                cci.stage.module = sm;
                cci.stage.pName = "main";
                cci.stage.pSpecializationInfo = &si;
                cci.layout = pl;
                VkPipeline pipe;
                VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cci, nullptr, &pipe));

                const float pc[2] = {0.999f, 1e-6f};
                double variant_best = 0, total_s = 0;
                int zero_runs = 0;
                // At least 3 dispatches, and until --seconds of GPU time is measured.
                for (int rep = 0; rep < 3 || total_s < seconds; ++rep) {
                    VK(vkResetCommandBuffer(cb, 0));
                    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    VK(vkBeginCommandBuffer(cb, &cbbi));
                    vkCmdResetQueryPool(cb, qp, 0, 2);
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
                    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
                    vkCmdDispatch(cb, groups * (max_local / local), 1, 1);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
                    VK(vkEndCommandBuffer(cb));
                    VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    sub.commandBufferCount = 1;
                    sub.pCommandBuffers = &cb;
                    VK(vkQueueSubmit(queue, 1, &sub, fence));
                    VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
                    VK(vkResetFences(dev, 1, &fence));
                    uint64_t ts[2];
                    VK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8,
                                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                    const uint64_t mask = qf[family].timestampValidBits >= 64
                        ? ~uint64_t(0) : ((uint64_t(1) << qf[family].timestampValidBits) - 1);
                    const double s = double((ts[1] - ts[0]) & mask) * props.limits.timestampPeriod * 1e-9;
                    if (s <= 0) {
                        if (++zero_runs >= 100)
                            throw std::runtime_error("100 dispatches in a row timed as 0 s: "
                                                     "the timestamps do not advance");
                        continue;
                    }
                    zero_runs = 0;
                    total_s += s;
                    const double invocations = double(groups) * max_local;
                    const double flops = invocations * iters * acc * 4 * 2;
                    variant_best = std::max(variant_best, flops / s / 1e9);
                }
                const std::string clock = gpu_clocks();
                std::printf("  ACC %2d, workgroup %3u: %8.1f GFLOP/s  (clock: %s)\n", acc, local,
                            variant_best, clock.c_str());
                if (variant_best > best) {
                    best = variant_best;
                    best_what = "ACC " + std::to_string(acc) + ", workgroup " + std::to_string(local);
                    best_clock = clock;
                }
                vkDestroyPipeline(dev, pipe, nullptr);
            }
            vkDestroyShaderModule(dev, sm, nullptr);
        }
        std::printf("peak: %.1f GFLOP/s FP32 FMA (%s), clock: %s\n", best, best_what.c_str(),
                    best_clock.c_str());

        vkDestroyFence(dev, fence, nullptr);
        vkDestroyQueryPool(dev, qp, nullptr);
        vkDestroyCommandPool(dev, cpool, nullptr);
        vkDestroyDescriptorPool(dev, pool, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkFreeMemory(dev, mem, nullptr);
        vkDestroyBuffer(dev, buf, nullptr);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(instance, nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vkpeak: %s\n", e.what());
        return 1;
    }
    return 0;
}
