// dispatch-latency, Vulkan: the cost of one compute dispatch, as a round trip from
// the host and as one link of a chain of dependent dispatches in one submission.
#include "common.hpp"

#include <vulkan/vulkan.h>

#include <fstream>
#include <stdexcept>

#define VK(x)                                                                              \
    do {                                                                                   \
        VkResult r_ = (x);                                                                 \
        if (r_ != VK_SUCCESS)                                                              \
            throw std::runtime_error(std::string(#x) + " failed: " + std::to_string(r_));  \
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

int main(int argc, char** argv) {
    const dl::options o = dl::parse(argc, argv);
    try {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "dispatch-latency";
        app.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst;
        VK(vkCreateInstance(&ici, nullptr, &inst));
        uint32_t nd = 0;
        VK(vkEnumeratePhysicalDevices(inst, &nd, nullptr));
        if (nd == 0) throw std::runtime_error("no Vulkan device");
        std::vector<VkPhysicalDevice> devs(nd);
        VK(vkEnumeratePhysicalDevices(inst, &nd, devs.data()));
        VkPhysicalDevice pd = devs[0];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
        uint32_t fam = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i)
            if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits > 0) { fam = i; break; }
        if (fam == UINT32_MAX) throw std::runtime_error("no compute queue with timestamps");
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = fam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VkDevice dev;
        VK(vkCreateDevice(pd, &dci, nullptr, &dev));
        VkQueue q;
        vkGetDeviceQueue(dev, fam, 0, &q);

        // One host-visible word: its final value checks that every dispatch ran.
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 256;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VkBuffer buf;
        VK(vkCreateBuffer(dev, &bci, nullptr, &buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, buf, &req);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        const VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { mt = i; break; }
        if (mt == UINT32_MAX) throw std::runtime_error("no host-visible coherent memory");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        VkDeviceMemory mem;
        VK(vkAllocateMemory(dev, &mai, nullptr, &mem));
        VK(vkBindBufferMemory(dev, buf, mem, 0));
        uint32_t* word = nullptr;
        VK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&word)));
        *word = 0;

        VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.bindingCount = 1;
        dlci.pBindings = &b;
        VkDescriptorSetLayout dsl;
        VK(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl));
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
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

        const auto spv = read_spv(std::string(DL_SPV_DIR) + "/add_one.spv");
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4;
        smci.pCode = spv.data();
        VkShaderModule sm;
        VK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        VkPipeline pipe;
        VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex = fam;
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool cpool;
        VK(vkCreateCommandPool(dev, &cpi, nullptr, &cpool));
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

        const uint64_t mask = qf[fam].timestampValidBits >= 64
            ? ~uint64_t(0) : ((uint64_t(1) << qf[fam].timestampValidBits) - 1);
        auto device_us = [&]() {
            uint64_t ts[2];
            VK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8,
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            return double((ts[1] - ts[0]) & mask) * props.limits.timestampPeriod * 1e-3;
        };
        // n dispatches, each made visible to the next by a barrier, between two timestamps.
        auto record = [&](int n) {
            VK(vkResetCommandBuffer(cb, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK(vkBeginCommandBuffer(cb, &bi));
            vkCmdResetQueryPool(cb, qp, 0, 2);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            for (int i = 0; i < n; ++i) {
                if (i) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                                            nullptr, 0, nullptr);
                vkCmdDispatch(cb, 1, 1, 1);
            }
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            // The shader writes made visible to the host's read of the word after the
            // fence (a fence alone does not), after the end timestamp so it is not timed.
            VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            hb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &hb, 0, nullptr, 0, nullptr);
            VK(vkEndCommandBuffer(cb));
        };
        auto submit_wait = [&]() {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            VK(vkQueueSubmit(q, 1, &si, fence));
            VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            VK(vkResetFences(dev, 1, &fence));
        };

        char name[300];
        std::snprintf(name, sizeof name, "%s (Vulkan %u.%u, driver 0x%x)", props.deviceName,
                      VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
                      props.driverVersion);
        dl::header("Vulkan", name, o);
        uint64_t expected = 0;

        // 1. Record, submit and wait for one dispatch, every time.
        std::vector<double> host, devt;
        for (int i = 0; i < o.warmup + o.samples; ++i) {
            const double t0 = dl::now_us();
            record(1);
            submit_wait();
            const double t1 = dl::now_us();
            ++expected;
            if (i >= o.warmup) { host.push_back(t1 - t0); devt.push_back(device_us()); }
        }
        dl::row("round trip: record + submit + wait", dl::summarize(host));
        dl::row("one dispatch on the device clock", dl::summarize(devt));

        // 2. The same command buffer, submitted again: no recording.
        host.clear();
        record(1);
        for (int i = 0; i < o.warmup + o.samples; ++i) {
            const double t0 = dl::now_us();
            submit_wait();
            const double t1 = dl::now_us();
            ++expected;
            if (i >= o.warmup) host.push_back(t1 - t0);
        }
        dl::row("round trip: submit + wait (pre-recorded)", dl::summarize(host));

        // 3. A chain of dependent dispatches in one submission.
        host.clear();
        devt.clear();
        record(o.chain);
        for (int i = 0; i < 2 + o.chains; ++i) {
            const double t0 = dl::now_us();
            submit_wait();
            const double t1 = dl::now_us();
            expected += uint64_t(o.chain);
            if (i >= 2) { host.push_back((t1 - t0) / o.chain); devt.push_back(device_us() / o.chain); }
        }
        dl::row("chained: per dispatch, host clock", dl::summarize(host));
        dl::row("chained: per dispatch, device clock", dl::summarize(devt));

        const bool ok = *word == uint32_t(expected);
        std::printf("check: the word is %u, %s %llu dispatches\n", *word, ok ? "matching" : "NOT matching",
                    static_cast<unsigned long long>(expected));
        vkDeviceWaitIdle(dev);
        vkDestroyFence(dev, fence, nullptr);
        vkDestroyQueryPool(dev, qp, nullptr);
        vkDestroyCommandPool(dev, cpool, nullptr);
        vkDestroyPipeline(dev, pipe, nullptr);
        vkDestroyShaderModule(dev, sm, nullptr);
        vkDestroyDescriptorPool(dev, pool, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkUnmapMemory(dev, mem);
        vkFreeMemory(dev, mem, nullptr);
        vkDestroyBuffer(dev, buf, nullptr);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(inst, nullptr);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "dispatch-latency: %s\n", e.what());
        return 1;
    }
}
