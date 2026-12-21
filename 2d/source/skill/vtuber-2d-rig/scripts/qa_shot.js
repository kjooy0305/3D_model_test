// 헤드리스 크로미움으로 Studio 를 열어 포즈별 화면을 찍는다.
// 실행: S=<scratchpad> LD_LIBRARY_PATH=$S/pw/env/lib node build/qa_shot.js [url] [only-name-prefix]
const S = process.env.S;
const { chromium } = require(S + '/pw/node_modules/playwright');
const path = require('path');
const OUT = path.join(__dirname, '..', 'qa');
const URL = process.argv[2] || 'http://127.0.0.1:6000/';
const ONLY = process.argv[3] || '';
const Z = { AX: 'ParamAngleX', AY: 'ParamAngleY', AZ: 'ParamAngleZ' };
const base = { ParamAngleX: 0, ParamAngleY: 0, ParamAngleZ: 0, ParamEyeLOpen: 1, ParamEyeROpen: 1, ParamEyeLSmile: 0, ParamEyeRSmile: 0,
  ParamEyeBallX: 0, ParamEyeBallY: 0, ParamMouthOpenY: 0, ParamMouthForm: 0, ParamBodyAngleX: 0, ParamBodyAngleY: 0, ParamBodyAngleZ: 0, ParamArmL: 0, ParamArmR: 0 };
const VIEW = { full: [0.88, 0, -0.06], head: [2.5, 0, -1.62], face: [5.0, 0, -3.5], upper: [1.6, 0, -0.62] };
const shots = [
  ['01_neutral_full', {}, 'full'], ['02_neutral_head', {}, 'head'], ['03_neutral_face', {}, 'face'],
  ['04_yaw_left', { ParamAngleX: -30 }, 'head'], ['05_yaw_right', { ParamAngleX: 30 }, 'head'],
  ['06_pitch_up', { ParamAngleY: 30 }, 'head'], ['07_pitch_down', { ParamAngleY: -30 }, 'head'],
  ['08_roll_left', { ParamAngleZ: -30 }, 'head'], ['09_roll_right', { ParamAngleZ: 30 }, 'head'],
  ['10_blink', { ParamEyeLOpen: 0, ParamEyeROpen: 0 }, 'face'], ['11_half_blink', { ParamEyeLOpen: 0.45, ParamEyeROpen: 0.45 }, 'face'],
  ['12_mouth_open', { ParamMouthOpenY: 1 }, 'face'], ['13_mouth_half', { ParamMouthOpenY: 0.4 }, 'face'],
  ['14_arms_up', { ParamArmL: 1, ParamArmR: 1 }, 'upper'], ['15_arms_down', { ParamArmL: -1, ParamArmR: -1 }, 'upper'],
  ['16_arm_L_only', { ParamArmL: 1, ParamArmR: 0 }, 'upper'], ['17_arm_R_half', { ParamArmR: -0.5 }, 'upper'],
  ['18_combo', { ParamAngleX: 25, ParamAngleY: -15, ParamAngleZ: 12, ParamBodyAngleX: 8, ParamBodyAngleZ: -5, ParamArmL: -1, ParamArmR: 1, ParamMouthOpenY: 0.6 }, 'full'],
  ['19_gaze_smile', { ParamEyeBallX: 0.9, ParamEyeBallY: -0.5, ParamEyeLSmile: 1, ParamEyeRSmile: 1, ParamMouthForm: 1 }, 'face'],
  ['20_yaw_left_face', { ParamAngleX: -30 }, 'face'], ['21_yaw_right_face', { ParamAngleX: 30 }, 'face'],
  ['22_roll_full', { ParamAngleZ: 30 }, 'full'], ['24_roll15_upper', { ParamAngleZ: -15 }, 'upper'], ['25_roll30_upper', { ParamAngleZ: 30 }, 'upper'], ['23_body_lean', { ParamBodyAngleX: 15, ParamBodyAngleZ: 10 }, 'full'],
];
(async () => {
  const b = await chromium.launch({ executablePath: S + '/pw/browsers/chromium_headless_shell-1260/chrome-headless-shell-linux64/chrome-headless-shell',
    args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--explicitly-allowed-ports=6000'] });
  const ctx = await b.newContext({ viewport: { width: 1440, height: 900 }, locale: 'ko-KR' });
  await ctx.addInitScript(() => { try { localStorage.setItem('live2d-studio-tour-done', '1'); localStorage.setItem('live2d-studio-bgm-consent', 'off'); } catch {} });
  const p = await ctx.newPage();
  const errs = [];
  p.on('console', m => { if (m.type() === 'error') errs.push('console: ' + m.text().slice(0, 200)); });
  p.on('pageerror', e => errs.push('PAGEERR ' + e.message));
  p.on('requestfailed', r => errs.push('REQFAIL ' + r.url().slice(0, 140)));
  p.on('response', r => { if (r.status() >= 400) errs.push('HTTP ' + r.status() + ' ' + r.url().slice(0, 140)); });
  await p.goto(URL + '?char=mychar'); await p.waitForTimeout(9000);
  console.log('title', await p.title(), '| demo hook', await p.evaluate(() => !!window.__studioDemo));
  if (!ONLY) await p.screenshot({ path: path.join(OUT, '00_studio_ui.png') });
  // 화면에서 캐릭터만 보이게: 스테이지 캔버스만 잘라 찍는다
  const canvas = p.locator('canvas').first();
  for (const [name, params, view] of shots) {
    if (ONLY && !new RegExp(ONLY).test(name)) continue;
    await p.evaluate(([prm, v]) => {
      window.__studioDemo.setMockTracking({ enabled: true, params: prm });
      window.__studioDemo.setRenderView(v[0], v[1], v[2]);
    }, [{ ...base, ...params }, VIEW[view]]);
    await p.waitForTimeout(4500);
    await p.screenshot({ path: path.join(OUT, name + '.png'), clip: { x: 285, y: 72, width: 822, height: 770 } });
    console.log('shot', name);
  }
  console.log('errors', JSON.stringify([...new Set(errs)], null, 1));
  await b.close();
})();
