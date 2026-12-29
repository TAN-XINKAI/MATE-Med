// Optional 2x raster for slides. Node 22 and @resvg/resvg-js, see docs/GALLERY.md.
const { Resvg } = require('@resvg/resvg-js');
const { readFileSync, writeFileSync } = require('node:fs');
const { crc32 } = require('node:zlib');
const { createHash } = require('node:crypto');
const { join } = require('node:path');
const base = join(__dirname, '..', 'assets', '07-transitions');
const svg = readFileSync(base + '.svg', 'utf8').replace(/\r\n/g, '\n');
const png = new Resvg(svg, {
  fitTo: {mode: 'zoom', value: 2},
  font: {defaultFontFamily: process.platform === 'win32' ? 'Arial' : 'Liberation Sans'}
}).render().asPng();
const hash = createHash('sha256').update(svg).digest('hex');
const text = Buffer.from('tEXtSVG-SHA256\0' + hash);
const size = Buffer.alloc(4), checksum = Buffer.alloc(4);
size.writeUInt32BE(text.length - 4);
checksum.writeUInt32BE(crc32(text));
// Insert the source stamp before IEND.
writeFileSync(base + '.png', Buffer.concat([png.subarray(0,-12), size, text, checksum, png.subarray(-12)]));
