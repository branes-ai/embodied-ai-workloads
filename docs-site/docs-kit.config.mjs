// The docs site's configuration: everything docs-kit does not default.
// https://github.com/branes-ai/docs-kit
export default {
  repo: 'embodied-ai-workloads',
  title: 'Embodied AI Workloads',
  description: 'Linear-algebra workloads of embodied AI, measured on MTL5 across CPU and accelerator backends.',
  // The session logs are working records, not documentation.
  unpublished: ['sessions'],
  // Equations in the documents ($…$, $$…$$), rendered with KaTeX at build time.
  math: true,
  accent: {
    dark: { low: '#1f142f', accent: '#7540bf', high: '#d5c1f0' },
    light: { low: '#e0d3f3', accent: '#451d7c', high: '#1b0c31' },
  },
  // The C++ API reference, once the repo has public headers:
  // api: {
  //   name: 'Embodied AI Workloads C++ API',
  //   brief: '…',
  //   input: ['sdk/include'],
  // },
};
