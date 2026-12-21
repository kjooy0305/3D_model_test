const S = process.env.S; const { chromium } = require(S + '/pw/node_modules/playwright');
(async () => {
  const b = await chromium.launch({ executablePath: S + '/pw/browsers/chromium_headless_shell-1260/chrome-headless-shell-linux64/chrome-headless-shell',
    args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--explicitly-allowed-ports=6000'] });
  const ctx = await b.newContext({ viewport: { width: 1440, height: 900 }, locale: 'ko-KR' });
  await ctx.addInitScript(() => { localStorage.setItem('live2d-studio-tour-done', '1'); localStorage.setItem('live2d-studio-bgm-consent', 'off'); });
  const p = await ctx.newPage(); await p.goto('http://127.0.0.1:6000/?char=mychar'); await p.waitForTimeout(9000);
  console.log(JSON.stringify(await p.evaluate(() => [...document.querySelectorAll('canvas')].map(c => { const r = c.getBoundingClientRect(); return [c.className.slice(0, 60), c.width, c.height, Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)]; }))));
  await p.screenshot({ path: __dirname + '/../qa/00_studio_ui.png' }); await b.close();
})();
