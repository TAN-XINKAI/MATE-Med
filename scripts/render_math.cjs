// Offline compatibility test. Never submit local Markdown to a remote renderer.
const { readFileSync } = require('node:fs');
const { mathjax } = require('mathjax-full/js/mathjax.js');
const { TeX } = require('mathjax-full/js/input/tex.js');
const { SVG } = require('mathjax-full/js/output/svg.js');
const { liteAdaptor } = require('mathjax-full/js/adaptors/liteAdaptor.js');
const { RegisterHTMLHandler } = require('mathjax-full/js/handlers/html.js');
require('mathjax-full/js/input/tex/ams/AmsConfiguration.js');
const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({
  packages: ['base', 'ams'],
  formatError: (_, err) => { throw new Error(err.message); }
});
const doc = mathjax.document('', {InputJax: tex, OutputJax: new SVG({fontCache: 'none'})});
const formulas = JSON.parse(readFileSync(0, 'utf8'));
for (const [source, text, display] of formulas) {
  try {
    const svg = adaptor.outerHTML(doc.convert(text, {display}));
    if (!svg.includes('<svg') || /data-mjx-error|merror/.test(svg)) {
      throw new Error('Invalid MathJax SVG');
    }
  } catch (e) {
    throw new Error(source + ' ' + e.message + ' in ' + text);
  }
}
console.log('PASS | MathJax rendered ' + formulas.length + ' expressions (base + AMS).');
