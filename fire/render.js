#!/usr/bin/env node
/*
 * Render index.html frame by frame with headless Chromium and pipe the frames into ffmpeg.
 *
 *   node render.js                       # full film -> fire.mp4 (1920x1080, 30 fps, with audio.wav)
 *   FPS=60 OUT=fire60.mp4 node render.js
 *   node render.js --stills 1,3,6,10     # write PNG stills at those seconds into stills/
 *
 * The page exposes window.renderFrame(t): every frame is a pure function of time,
 * so the renderer simply steps t = frame / fps and screenshots the canvas.
 */
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');
const { once } = require('events');
let chromium;
try { ({ chromium } = require('playwright')); }
catch { ({ chromium } = require(path.join(require('child_process').execSync('npm root -g').toString().trim(), 'playwright'))); }

const FPS = Number(process.env.FPS || 30);
const OUT = process.env.OUT || path.join(__dirname, 'fire.mp4');
const AUDIO = path.join(__dirname, 'audio.wav');

(async () => {
  const browser = await chromium.launch({ args: ['--force-color-profile=srgb', '--disable-gpu-vsync'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  page.on('pageerror', e => { console.error('page error:', e.message); process.exitCode = 1; });
  await page.goto('file://' + path.join(__dirname, 'index.html') + '?render=1');
  await page.waitForFunction('window.__ready === true');
  const duration = await page.evaluate('window.DURATION');
  const canvas = await page.$('canvas');

  const si = process.argv.indexOf('--stills');
  if (si > 0) {
    const times = process.argv[si + 1].split(',').map(Number);
    const dir = path.join(__dirname, 'stills');
    fs.mkdirSync(dir, { recursive: true });
    for (const t of times) {
      await page.evaluate(tt => window.renderFrame(tt), t);
      await canvas.screenshot({ path: path.join(dir, `t${String(t).replace('.', '_')}.png`) });
    }
    await browser.close();
    console.log(`wrote ${times.length} stills to ${dir}`);
    return;
  }

  const total = Math.round(duration * FPS);
  const args = ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-i', '-'];
  if (fs.existsSync(AUDIO)) args.push('-i', AUDIO);
  args.push('-c:v', 'libx264', '-preset', 'slow', '-crf', String(process.env.CRF || 22), '-pix_fmt', 'yuv420p');
  if (fs.existsSync(AUDIO)) args.push('-c:a', 'aac', '-b:a', '192k', '-shortest');
  args.push('-movflags', '+faststart', OUT);
  const ff = spawn('ffmpeg', args, { stdio: ['pipe', 'inherit', 'inherit'] });

  const t0 = Date.now();
  for (let f = 0; f < total; f++) {
    await page.evaluate(tt => window.renderFrame(tt), f / FPS);
    const buf = await canvas.screenshot({ type: 'png' });
    if (!ff.stdin.write(buf)) await once(ff.stdin, 'drain');
    if (f % FPS === 0) process.stdout.write(`\rframe ${f}/${total}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
  ff.stdin.end();
  const [code] = await once(ff, 'close');
  await browser.close();
  console.log(`\n${code === 0 ? 'wrote' : 'ffmpeg failed for'} ${OUT} (${total} frames, ${((Date.now() - t0) / 1000).toFixed(0)}s)`);
  if (code !== 0) process.exitCode = 1;
})();
