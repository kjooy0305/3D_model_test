---
name: vtuber-2d-rig
description: 이미 분리된 캐릭터 레이어(PNG)로 Live2D 식 2D 버츄얼 아바타를 만든다. 오픈소스 langcore-live2d-studio(무 SDK WebGL2, MediaPipe 얼굴 추적)가 읽는 캐릭터 팩(pack.json + rig.json + parts/*.png, schema 2)을 파이썬으로 조립하고, 없는 눈·입 속은 코드로 그려 넣고, 헤드리스 크로미움으로 포즈·깜빡임·입·팔·움직임 연속성을 찍어 검증한다. "2D 리깅", "버츄얼 아바타", "Live2D 처럼 움직이게", "레이어로 아바타 만들기", "langcore 팩 만들기" 같은 요청에 쓴다.
---

# 분리 레이어 → 2D 버츄얼 아바타 (langcore Studio 팩)

엔진: https://github.com/Misakago/langcore-live2d-studio (AGPL-3.0). 엔진 코드는 고치지 않고 **팩 데이터만** 만든다.
스키마는 추측하지 말고 클론한 저장소에서 읽는다: `src/characters/parseRig.ts`, `src/characters/registry.ts`, `src/engine/partRole.ts`, `src/engine/webglRenderer.ts`(역할별 변형), 기존 `public/characters/*/rig.json`.

## 순서

1. **입력 확인** — 레이어마다 알파 경계 상자, 반투명 픽셀 수, 알파 섬(부스러기) 개수를 찍고, 전부 겹친 그림을 원본과 나란히 본다(`scripts/contact.py` 참고). 여기서 찾은 문제(잘린 가장자리, 이마 위 어두운 띠, 빠진 조각)를 먼저 적어 둔다.
2. **캔버스 정하기** — 엔진의 흔들림·시차 값이 폭 864 캔버스 px 기준 상수다. 원본이 커도 **논리 캔버스는 폭 864**(3:4 → 864x1152, 9:16 → 864x1536)로 두고 `bounds`/`pivot` 만 축소한다. 텍스처는 원본 해상도 그대로(얼굴은 2배, 눈·입은 4배) 둬도 된다 — `bounds` 에 늘려 붙는다.
3. **파츠 이름 = 역할** — 엔진은 파츠 id 접두사로 움직임을 정한다(`partRole.ts`). 이 스킬에서 쓴 대응은 아래 표.
4. **없는 파츠 만들기** — 눈·입 속은 원본을 확대해 좌표를 재고 PIL 로 그린다(아래 "눈", "입").
5. **팩 쓰기** — `rig.json`(schema 2, 픽셀 좌표), `pack.json`(schema 1, `zh-CN` 과 `en` i18n 필수), `LICENSE.md`, `avatar.png`. 독립 팩은 `assetBase: "."` + `./parts/x.png`, 저장소 내장은 `./characters/<id>` + `./characters/<id>/parts/x.png`.
6. **Studio 에 넣고 빌드** — `src/characters/<id>/pack.json`, `public/characters/<id>/` 에 복사 → `npm run check:packs` → `npm run build`(`base: './'` 라 하위 경로에서도 돈다). `order` 를 가장 작게 주면 첫 화면 캐릭터가 된다.
7. **눈으로 검증** — `scripts/qa_shot.js`(포즈별), `scripts/qa_motion.js` + `scripts/qa_strips.py`(값을 조금씩 바꾼 연속 띠). 찍은 그림을 실제로 열어 본다.

## 역할 대응표 (이 엔진 기준)

| 레이어 | 파츠 id | 움직임 |
|---|---|---|
| 뒷머리 (머리~어깨) | `back_hair` | 머리를 따라 돌고 2단 흔들림 |
| 뒷머리 (어깨 아래 긴 부분) | `skirt_<이름>_back` | 몸을 따라가고 옷자락처럼 흔들림 (아래 "긴 머리" 참고) |
| 목+몸통+치마+다리 | `body_inner` (16x36) | 목 굽힘, 숨쉬기 |
| 겉옷 앞 | `jacket_torso` | 숨쉴 때 벌어짐, 밑단 흔들림 |
| 겉옷 뒷자락 | `skirt_<이름>_back` | 옷자락 흔들림 (뒤 레이어) |
| 가방·파우치 | `hip_pouch_<이름>` | 피벗(끈 위쪽) 기준 흔들림 |
| 팔 | `arm_R`(화면 왼쪽) / `arm_L` | 피벗(어깨) 기준 회전 ±약 14° |
| 얼굴 | `face_base` | 귀가 붙어 있어도 된다 |
| 눈 | `eye_{R,L}_sclera / iris / highlight_main / highlight_sub / lashes_lower / lashes_upper / crease / closed` | 흰자가 스텐실 마스크(`clipBy`) |
| 입 | `mouth_cavity`(마스크) `mouth_tongue` `mouth_teeth` `mouth_lip_open` `mouth_pout` `mouth_closed` | |
| 눈썹 | `brow_R` / `brow_L` | |
| 옆머리 | `hair_side_R` / `hair_side_L` | 2단 흔들림 |
| 앞머리+정수리 | `hair_bangs` | 이마 그림자, 속눈썹·눈썹 비침 |
| 머리 리본 | `bow_head_<이름>` | 머리를 따라가며 통통 튐 |

`_R` 은 캐릭터의 오른쪽 = **화면 왼쪽**. `group` 은 `hair|head|face|accessory|body` 만 된다.

## 눈 (레이어에 없을 때)

- 원본 눈 부분을 10배 확대하고 10px 격자를 그려 좌표를 읽는다. 윗속눈썹은 닫힌 다각형(윗변 → 아랫변), 흰자는 눈꺼풀 밑까지 넉넉히, 홍채는 **눈꺼풀에 가려진 부분까지 완전한 원판**으로 그린다. 색은 원본에서 샘플.
- 8배로 그리고 4배로 줄여 저장(계단 없음). 점은 Catmull-Rom 으로 이어 준다.
- 깜빡임 원리(기본 모드): 흰자가 높이 58% 지점을 기준으로 납작해지며 사라지고(`open<0.16`), 윗속눈썹이 내려오다 옅어지고, `open<0.32` 부터 `eye_*_closed` 가 나타난다. 엔진이 감은 눈 가운데를 약 3px 더 아래로 휘므로 **감은 눈 선은 거의 평평하게** 그린다.
- **깜빡임은 `render.lashBend: true` 를 먼저 써 본다.** 기본 모드는 `open` 0.24~0.16 에서 속눈썹·흰자·감은 선이 반투명으로 겹쳐 보인다(값 훑기 띠로 확인됨). `lashBend` 는 윗속눈썹이 흰자 윗변을 타고 내려와 그대로 감은 선이 되므로 겹침이 없다.
- 눈 옆 세로선(눈매 테두리)을 `lashes_lower` 에 넣으면 눈이 감겨도 남는다. 따로 `eye_*_rim` 파츠로 빼고 `clipBy: eye_*_sclera` 를 줘서 흰자와 함께 사라지게 한다.
- 깜빡임은 한 장(다 감은 것)만 보지 말고 `open` 1 → 0 을 8~9 단계로 훑어 중간 단계를 본다.
- 앞머리가 눈꼬리를 덮으면 속눈썹이 28% 로만 비친다. 원본처럼 진하게 보여야 하는 눈꼬리는 같은 크기 텍스처의 `eye_L_lashes_upper_wing` 을 `overBangs: false`, 앞머리보다 높은 `zIndex` 로 한 장 더 둔다(같은 bounds 여야 같이 움직인다).
- 눈·눈썹은 옆머리보다 위, 앞머리보다 아래.

## 입

닫힌 입 선은 원본 그대로 `mouth_closed`. 벌린 입은 어두운 속(`mouth_cavity`, 구멍 없이 꽉 채움) + 그보다 크게 그린 이·혀(`clipBy: mouth_cavity`) + 테두리(`mouth_lip_open`). 엔진은 속을 위에서 24% 지점 기준으로 세로 0.24~1.16배 늘린다 — 다 벌린 모양으로 그려 둔다.

## 자주 걸리는 것

- **이마 위 어두운 띠**: 머리 조각을 상자로 잘라 만들었으면 상자 위쪽 정수리가 앞머리에 없어 뒷머리 안쪽 그늘이 보인다. 원본에서 정수리(뒷머리 알파 안쪽)를 잘라 앞머리 위에 붙인다.
- **상자 아래에서 잘린 옆머리**: 잘린 줄에서 시작해 "밝고 채도 낮은 픽셀"만 따라 원본을 번지기(`binary_propagation`)로 채우면 가닥 끝까지 이어진다. 외곽선은 3px 팽창으로 포함.
- **긴 머리**: 허리까지 오는 뒷머리를 `back_hair` 한 장으로 두면 고개를 기울일 때 전체가 판자처럼 돈다. 어깨 높이에서 위(머리를 따라감)와 아래(몸을 따라감)로 나누고 80~100px 알파 그라데이션으로 겹친다.
- **턱 그림자**: `neck_shadow` 는 72% 로 옅어진다. 원본이 검은 그림자면 목 텍스처에 직접 그려 넣는다.
- **작은 파츠 청소**: 알파 섬 제거 기준(px)을 코·입 선·눈썹에는 0 으로. 안 그러면 입이 통째로 지워진다.
- **투명 픽셀 색**: 완전 투명한 곳의 RGB 를 가장 가까운 불투명 색으로 채워야 밉맵에서 검은 테가 안 생긴다.
- `faceTurn`(머리 곡면 투영)은 기준 캐릭터 한 명에서만 검증된 기능이다. 귀가 붙은 얼굴에는 켜지 말 것.

## 헤드리스 검증

- Playwright + chromium headless shell, `--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --ignore-gpu-blocklist`. 6000 번 포트는 크로미움이 막으므로 `--explicitly-allowed-ports=6000`.
- 첫 방문 창 끄기: `localStorage['live2d-studio-tour-done']='1'`, `['live2d-studio-bgm-consent']='off'`.
- 값 넣기: `window.__studioDemo.setMockTracking({enabled:true, params:{ParamAngleX:30,...}})`, 화면: `setRenderView(zoom, panX, panY)`. 캔버스 y 를 화면 가운데에 두려면 `panY = -(1 - 2*y/H) * zoom`.
- 소프트웨어 GL 은 초당 몇 장밖에 못 그린다. 포즈를 바꾼 뒤 3~5초 기다리고 찍고, `deviceScaleFactor` 는 1 로 둔다. **여기서 잰 FPS 는 실제 기기 성능이 아니다.**
- `/api/presence`, `/api/iphone/status`, `/api/obs/status` 의 404/501 은 정적 서버에서 정상.
- 실제 카메라 추적은 헤드리스에서 확인할 수 없다. 그렇게 보고한다.

## 지킬 것

- 그림은 주인 것이다. 허락 없이 공개 저장소·외부 서비스에 올리지 않는다(스킬 저장소에도 그림을 넣지 않는다).
- API 키는 파일·명령·기록에 남기지 않는다. 대화에 붙여 넣은 키는 권한 600 파일로 옮기고 기록에서 같은 길이로 가린다.
- `pip install` 로 numpy 등을 올리지 않는다(다른 도구가 깨진다). PIL·numpy·scipy 만으로 충분하다.

## scripts/

`build_pack.py` 는 한 캐릭터에 맞춘 **예시**다(눈 좌표·레이어 이름이 그 캐릭터 것). 새 캐릭터에는 구조를 그대로 두고 좌표와 레이어 이름만 바꾼다.

| 파일 | 하는 일 |
|---|---|
| `contact.py` | 레이어 접촉 시트, 경계 상자·반투명 수 출력 |
| `build_pack.py` | 레이어 → 팩(rig.json, pack.json, parts) + 원본과 재조립 비교 그림 |
| `install_to_studio.py` | 팩을 Studio 저장소에 내장 캐릭터로 복사(경로 변환) |
| `qa_shot.js` | 포즈별 스크린샷 |
| `qa_motion.js`, `qa_strips.py` | 값 훑기 연속 촬영 → 띠 그림 |
| `serve.sh` | 빌드본을 정해진 포트로 서비스 |
