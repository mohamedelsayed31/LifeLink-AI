# LifeLink AAC — New Web Application Starter

هذه نسخة **Web App جديدة**، لا تحتوي على Figma Developer Preview.
من المشروع القديم أعدنا استخدام: `server.py`, `bridge.py`, اختبارات Sockets، وقوائم طلبات المريض بعد تكييفها.
ملفات Python الخاصة بالكاميرا **تظل في E:\LifeLink_MediaPipe_Test** في هذه المرحلة لتجنب إعادة تثبيت المكتبات أو كسر بيئة Python العاملة.

## أين تفك الملف؟

فك مجلد `LifeLink_WebApp` على هذا المسار:

`E:\LifeLink_WebApp`

## هيكل المجلد

```
E:\LifeLink_WebApp
  backend\
    server.py
    bridge.py
    client.py
    requirements.txt
    tests\test_sockets.py
  web\
    package.json
    vite.config.ts
    index.html
    src\
      App.tsx
      main.tsx
      styles.css
      api\socket.ts
      data\catalog.ts
```

## خطوات التشغيل (4 نوافذ Terminal مستقلة)

أولاً اقفل أي نسخة قديمة من `server.py` / `uvicorn` / `npm run dev` تشغل المنافذ 5050 أو 8000 أو 8443.

### Terminal 1 — TCP Server

```powershell
cd E:\LifeLink_WebApp\backend
python server.py
```

قاعدة بيانات تجريبية جديدة ستُنشأ تلقائيًا في `backend\lifelink.db` عند أول تشغيل. بيانات المشروع القديم لا تُنقل.

### Terminal 2 — FastAPI Bridge

```powershell
cd E:\LifeLink_WebApp\backend
python -m pip install -r requirements.txt
python -m uvicorn bridge:app --host 127.0.0.1 --port 8000
```

اختبر `http://127.0.0.1:8000/health`.

**Bluetooth**: الكود المرفوع حاليًا يتوقع `E:\LifeLink_MediaPipe_Test\.venv\Scripts\python.exe` و`bluetooth_monitor.py` هناك. لو لم يكونا موجودين، الـBridge سيعمل ويطبع أن Monitor لم يبدأ. Bluetooth ليس مطلوبًا لأول تجربة للتطبيق الجديد.

### Terminal 3 — React Web App الجديد

```powershell
cd E:\LifeLink_WebApp\web
npm install
npm run dev
```

افتح `http://localhost:8443/`.

### Terminal 4 — YOLO/Object Control الخاص بالمريض (اختياري لأول تجربة)

اقفل أي برنامج تاني يستخدم كاميرا اللابتوب، وادخل شاشة **Patient Portal** واختر `Object (YOLO)` مع الغرفة 204، وبعدها:

```powershell
cd E:\LifeLink_MediaPipe_Test
.\.venv_yolo\Scripts\python.exe -u yolo_object_socket.py
```

تأكد من الإعدادات التي اشتغلت معك سابقًا:

```python
ALLOW_UNKNOWN_OBJECTS = False
SEND_COMMANDS = True
```

هذا البرنامج يبث الأوامر إلى TCP Server على 127.0.0.1:5050 في Room 204. لاحظ أن YOLO يمكن أن يخطئ في تصنيف الجسم؛ الاختبار ببيانات وهمية وتحت المراقبة فقط.

## تجربة End-to-End

1. افتح `http://localhost:8443/#/patient` في نافذة أولى. Room = 204.
2. افتح `http://localhost:8443/#/nurse` في نافذة ثانية.
3. في Patient، اضغط `COMFORT` ثم `Confirm`، وبعدها اضغط `Thirst / water` ثم `Confirm`، وبعدها `Send request to nurse` (يمكنك استخدام الماوس كبداية).
4. سترى الطلب يصل للـNurse Dashboard من الـTCP Server وSQLite.
5. اختر الطلب واضغط `Acknowledge receipt` ثم `Confirm action`.
6. ارجع للمريض. يجب أن تتغير الحالة إلى `ACKNOWLEDGED` من WebSocket.
7. بعدها من Nurse اضغط `Mark resolved` عند انتهاء المساعدة؛ يتغير Status المريض إلى `RESOLVED`.

**Keyboard fallback**: Arrow Left/Right للتنقل، Enter للتأكيد، Esc للرجوع.

## ما الذي لم ننفذه بعد؟

- كاميرا الممرضة المستقلة وتحكمها عبر MediaPipe أو YOLO (الخطوة التالية).
- التوثيق الفعلي للممرضين / تعيين الغرف/الأجهزة بمفاتيح آمنة.
- تجارب تعدد الأجهزة، انقطاع الاتصال، والتحقق من سلامة التعرف على الإيماءات والقفازات.
- نسخة استخدام طبي معتمدة: هذا ليس نظام نداء طوارئ بديلًا.

## ملفات من Figma لا تنقلها

لا تنسخ `.figma/`, `DeveloperPreview.tsx`, `ScreenRouter.tsx`, أو `vite.config.ts` القديم؛ المشروع الجديد مستقل عنها.

## الاختبارات

```powershell
cd E:\LifeLink_WebApp\backend
python -m unittest discover -s tests -v
```
