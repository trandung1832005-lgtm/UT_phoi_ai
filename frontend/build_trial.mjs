// Đóng gói trang dùng thử thành MỘT file HTML tự chứa: node build_trial.mjs [esbuild]
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
const esb = process.argv[2] || 'node_modules/.bin/esbuild';
mkdirSync('dist-trial', { recursive: true });
execFileSync(esb, ['src/trial.tsx', '--bundle', '--minify', '--format=iife', '--jsx=automatic', '--outdir=dist-trial',
  '--define:process.env.NODE_ENV="production"', '--log-level=warning'], { stdio: 'inherit' });
const js = readFileSync('dist-trial/trial.js', 'utf8').replace(/<\/script/gi, '<\\/script');
const css = readFileSync('dist-trial/trial.css', 'utf8');
writeFileSync('dist-trial/index.html', `<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>LungScan AI — dùng thử</title>
<style>${css}</style></head><body><div id="root"></div><script>${js}</script></body></html>`);
console.log('dist-trial/index.html', (readFileSync('dist-trial/index.html').length / 1024).toFixed(0), 'KB');
