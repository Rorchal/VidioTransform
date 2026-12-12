#!/usr/bin/env node
/*
 * Vertical (1080x1920) renderer for index.html.
 *
 *   node render.js                         # timeline.json -> audio.wav -> video.mp4
 *   node render.js --stills 2,9,20,40      # PNG stills into stills/ for a quick look
 *   END=2 node render.js                   # only the first 2 seconds (pipeline smoke test)
 *
 * Every frame is window.renderFrame(t); the renderer steps t = frame / fps,
 * screenshots the canvas and pipes PNGs into ffmpeg together with the soundtrack.
 */
const path = require('path');
const fs = require('fs');
const { spawn, execFileSync, execSync } = require('child_process');
const { once } = require('events');
let chromium;
try { ({ chromium } = require('playwright')); }
catch { ({ chromium } = require(path.join(execSync('npm root -g').toString().trim(), 'playwright'))); }

const FPS = Number(process.env.FPS || 30);
const OUT = process.env.OUT || path.join(__dirname, 'video.mp4');
const AUDIO = path.join(__dirname, 'audio.wav');

(async () => {
  const browser = await chromium.launch({ args: ['--force-color-profile=srgb'] });
  const page = await browser.newPage({ viewport: { width: 1080, height: 1920 }, deviceScaleFactor: 1 });
  page.on('pageerror', e => { console.error('page error:', e.message); process.exitCode = 1; });
  await page.goto('file://' + path.join(__dirname, 'index.html') + '?render=1');
  await page.waitForFunction('window.__ready === true');
  const canvas = await page.$('canvas');

  const si = process.argv.indexOf('--stills');
  if (si > 0) {
    const dir = path.join(__dirname, 'stills');
    fs.mkdirSync(dir, { recursive: true });
    const times = process.argv[si + 1].split(',').map(Number);
    for (const t of times) {
      await page.evaluate(tt => window.renderFrame(tt), t);
      await canvas.screenshot({ path: path.join(dir, `t${String(t).replace('.', '_')}.png`) });
    }
    console.log(`wrote ${times.length} stills, film length ${(await page.evaluate('window.DURATION')).toFixed(1)}s`);
    await browser.close();
    return;
  }

  // soundtrack follows the exact timeline of the page
  const timeline = await page.evaluate('window.TIMELINE');
  fs.writeFileSync(path.join(__dirname, 'timeline.json'), JSON.stringify(timeline, null, 1));
  execFileSync('python3', [path.join(__dirname, 'gen_audio.py')], { stdio: 'inherit' });

  const duration = Math.min(timeline.duration, Number(process.env.END || Infinity));
  const total = Math.round(duration * FPS);
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-i', '-',
    '-i', AUDIO, '-c:v', 'libx264', '-preset', 'slow', '-crf', String(process.env.CRF || 21), '-pix_fmt', 'yuv420p',
    '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', OUT], { stdio: ['pipe', 'inherit', 'inherit'] });
  const t0 = Date.now();
  for (let f = 0; f < total; f++) {
    await page.evaluate(tt => window.renderFrame(tt), f / FPS);
    const buf = await canvas.screenshot({ type: 'png' });
    if (!ff.stdin.write(buf)) await once(ff.stdin, 'drain');
  }
  ff.stdin.end();
  const [code] = await once(ff, 'close');
  await browser.close();
  console.log(`${code === 0 ? 'wrote' : 'ffmpeg failed for'} ${OUT} (${total} frames, ${duration.toFixed(1)}s video, ${((Date.now() - t0) / 1000).toFixed(0)}s render)`);
  if (code !== 0) process.exitCode = 1;
})();
