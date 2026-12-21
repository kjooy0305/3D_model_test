// 움직임 연속성 확인: 값 하나를 조금씩 바꿔 가며 찍어 띠(strip)로 붙여 볼 수 있게 한다. + 가만히 둔 상태(자동 깜빡임·숨쉬기) 연속 촬영
// 실행: S=<scratchpad> LD_LIBRARY_PATH=$S/pw/env/lib node build/qa_motion.js [url]
const S = process.env.S;
const { chromium } = require(S + '/pw/node_modules/playwright');
const path = require('path');
const OUT = path.join(__dirname, '..', 'qa', 'seq');
const URL = process.argv[2] || 'http://127.0.0.1:6000/';
const base = { ParamAngleX: 0, ParamAngleY: 0, ParamAngleZ: 0, ParamEyeLOpen: 1, ParamEyeROpen: 1, ParamEyeLSmile: 0, ParamEyeRSmile: 0,
  ParamEyeBallX: 0, ParamEyeBallY: 0, ParamMouthOpenY: 0, ParamMouthForm: 0, ParamBodyAngleX: 0, ParamBodyAngleY: 0, ParamBodyAngleZ: 0, ParamArmL: 0, ParamArmR: 0 };
const VIEW = { head: [2.5, 0, -1.62], face: [5.0, 0, -3.5], eyes: [8.0, 0, -5.75] };
const seqs = [
  ['blink', 'eyes', [1, 0.8, 0.6, 0.45, 0.32, 0.24, 0.16, 0.08, 0].map(v => ({ ParamEyeLOpen: v, ParamEyeROpen: v }))],
  ['mouth', 'face', [0, 0.1, 0.16, 0.3, 0.6, 1].map(v => ({ ParamMouthOpenY: v }))],
  ['yaw', 'head', [-30, -20, -10, 0, 10, 20, 30].map(v => ({ ParamAngleX: v }))],
  ['roll', 'head', [-20, -10, 0, 10, 20].map(v => ({ ParamAngleZ: v }))],
  ['pitch', 'head', [-30, -15, 0, 15, 30].map(v => ({ ParamAngleY: v }))],
];
(async () => {
  const b = await chromium.launch({ executablePath: S + '/pw/browsers/chromium_headless_shell-1260/chrome-headless-shell-linux64/chrome-headless-shell',
    args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--explicitly-allowed-ports=6000'] });
  const ctx = await b.newContext({ viewport: { width: 1440, height: 900 }, locale: 'ko-KR' });
  await ctx.addInitScript(() => { try { localStorage.setItem('live2d-studio-tour-done', '1'); localStorage.setItem('live2d-studio-bgm-consent', 'off'); } catch {} });
  const p = await ctx.newPage();
  const errs = []; p.on('pageerror', e => errs.push('PAGEERR ' + e.message));
  await p.goto(URL + '?char=mychar'); await p.waitForTimeout(9000);
  const clip = { x: 285, y: 72, width: 822, height: 770 };
  // 1) 아무것도 안 건드린 상태: 자동 깜빡임·숨쉬기·머리카락 흔들림이 도는지 (0.35초 간격 16장)
  await p.evaluate((v) => window.__studioDemo.setRenderView(v[0], v[1], v[2]), VIEW.face);
  await p.waitForTimeout(1500);
  if (!process.env.SKIP_IDLE) for (let i = 0; i < 16; i++) { await p.screenshot({ path: path.join(OUT, `idle_${String(i).padStart(2, '0')}.png`), clip }); await p.waitForTimeout(350); }
  console.log('raf fps (headless software GL, 참고용)', await p.evaluate(() => new Promise(r => { let n = 0; const t0 = performance.now(); const f = () => { n++; if (performance.now() - t0 < 3000) requestAnimationFrame(f); else r((n / 3).toFixed(1)); }; requestAnimationFrame(f); })));
  // 2) 값 훑기
  for (const [name, view, steps] of seqs) { if (process.env.ONLY && !process.env.ONLY.split(',').includes(name)) continue;
    for (let i = 0; i < steps.length; i++) {
      await p.evaluate(([prm, v]) => { window.__studioDemo.setMockTracking({ enabled: true, params: prm }); window.__studioDemo.setRenderView(v[0], v[1], v[2]); }, [{ ...base, ...steps[i] }, VIEW[view]]);
      await p.waitForTimeout(i === 0 ? 5000 : 3200);
      await p.screenshot({ path: path.join(OUT, `${name}_${i}.png`), clip });
    }
    console.log('seq', name);
  }
  console.log('errors', JSON.stringify(errs)); await b.close();
})();
