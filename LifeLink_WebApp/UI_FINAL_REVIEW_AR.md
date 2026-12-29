# LifeLink — Final UI Review (2026-11-18)

هذه حزمة مشروع كاملة مبنية على آخر ملف رفعه المستخدم:
`LifeLink_Original_Logic_Orange_Design_ONLY(2).zip`.

## التغييرات المقصودة (UI only)

1. تبسيط جمل صفحة البداية لتكون أقرب إلى واجهة نظام مستشفى، بدون Badge إضافي.
2. تحسين Shadows وSelected States للـCards والـNurse Requests والـHospital Map.
3. إضافة Subtle transition (320ms كحد أقصى) مع احترام `prefers-reduced-motion`.
4. تحسين Responsive Layout للشاشات الصغيرة؛ خريطة الغرف تصبح عمودين أقل من 420px.
5. مزامنة تركيز الغرفة في الخريطة عندما تتغير الغرفة المحددة من قائمة الطلبات.

## لم يتم تغييره

- `backend/` و`vision/`
- WebSocket / TCP / Camera / Hand / Object / Emergency logic
- START/STOP launchers and Voice Assistant / Emergency sound logic
- `web/src/api/socket.ts`

## الاختبارات

- Python unittest: 4/4 PASS.
- Syntax check: TypeScript transpile and CSS structural checks documented in this chat.
- Vite build and real browser end-to-end require local `npm ci` and camera access; npm dependencies could not be downloaded in this isolated check environment.

## تشغيل على Windows

من داخل `LifeLink_WebApp` استخدم `START_LIFELINK.bat` كما اعتدت، بعد تجهيز البيئة المعتادة، أو اتبع `START_HERE_AR.md`.

## نطاق صلاحية المشروع

LifeLink نموذج جامعي لا يغني عن زر نداء الطوارئ أو أنظمة المستشفى المعتمدة.
