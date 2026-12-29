/** IDs and request taxonomy adapted from the user's original LifeLink categories.ts.
 * Not imported from the Figma UI; this is independent Web App data.
 */
export type Lang = "en" | "ar";
export type Priority = "URGENT" | "HIGH" | "NORMAL";
export type Option = { id: string; en: string; ar: string };
export type Category = {
  id: string;
  en: string;
  ar: string;
  emoji: string;
  priority: Priority;
  options: Option[];
};
const item = (id: string, en: string, ar: string): Option => ({ id, en, ar });
export const categories: Category[] = [
  { id: "PAIN", en: "Pain", ar: "ألم", emoji: "🩹", priority: "NORMAL", options: [
    item("head", "Head", "الرأس"), item("chest", "Chest", "الصدر"), item("stomach", "Stomach", "البطن"),
    item("right_arm", "Right arm", "الذراع اليمنى"), item("left_arm", "Left arm", "الذراع اليسرى"), item("back", "Lower back", "أسفل الظهر"), item("legs", "Legs", "الساقان")
  ] },
  { id: "EMERGENCY", en: "Emergency", ar: "الطوارئ", emoji: "🚨", priority: "URGENT", options: [
    item("urgent_assistance", "Urgent assistance", "مساعدة عاجلة")
  ] },
  { id: "NURSE", en: "Call nurse", ar: "استدعاء الممرضة", emoji: "👩‍⚕️", priority: "NORMAL", options: [
    item("need_nurse_now", "Need nurse now", "أحتاج الممرضة"), item("need_assistance", "Need assistance", "أحتاج مساعدة"),
    item("ask_something", "Ask something", "لدي سؤال")
  ] },
  { id: "BATHROOM", en: "Bathroom", ar: "الحمام", emoji: "🚻", priority: "NORMAL", options: [
    item("need_toilet", "Need toilet", "أحتاج الحمام"), item("help_to_bathroom", "Help to bathroom", "المساعدة للحمام"),
    item("bedpan_or_urinal", "Bedpan / urinal", "وعاء التبول"), item("cleaning_or_change", "Cleaning or change", "تنظيف أو تغيير")
  ] },
  { id: "POSITION", en: "Position", ar: "تغيير الوضعية", emoji: "🛏️", priority: "NORMAL", options: [
    item("sit_up", "Sit up", "الجلوس"), item("turn_left", "Turn left", "الدوران يسارًا"), item("turn_right", "Turn right", "الدوران يمينًا"),
    item("adjust_pillow", "Adjust pillow", "تعديل الوسادة"), item("adjust_legs", "Adjust legs", "تعديل الساقين")
  ] },
  { id: "COMFORT", en: "Comfort & water", ar: "الراحة والمياه", emoji: "🥤", priority: "NORMAL", options: [
    item("too_cold", "Too cold", "أشعر بالبرد"), item("too_hot", "Too hot", "أشعر بالحر"), item("thirst", "Thirst / water", "عطشان / مياه"),
    item("cant_sleep", "Can't sleep", "لا أستطيع النوم"), item("noise", "Noise", "ضوضاء"), item("bright_light", "Bright light", "ضوء شديد")
  ] },
  { id: "BREATHING", en: "Breathing", ar: "التنفس", emoji: "🫁", priority: "HIGH", options: [
    item("difficulty_breathing", "Difficulty breathing", "صعوبة في التنفس"), item("suction_request", "Suction request", "طلب شفط"),
    item("mask_uncomfortable", "Mask uncomfortable", "قناع غير مريح"), item("cough", "Cough", "كحة")
  ] },
  { id: "FAMILY", en: "Family", ar: "الأسرة", emoji: "👪", priority: "NORMAL", options: [
    item("call_family", "Call family", "الاتصال بالأسرة"), item("request_visit", "Request visit", "طلب زيارة"), item("send_message", "Send message", "إرسال رسالة")
  ] },
  { id: "FEELINGS", en: "Feelings", ar: "المشاعر", emoji: "💬", priority: "NORMAL", options: [
    item("anxious", "Anxious", "قلق"), item("scared", "Scared", "خائف"), item("sad", "Sad", "حزين"),
    item("lonely", "Lonely", "وحيد"), item("tired", "Tired", "متعب")
  ] },
  { id: "PERSONAL_CARE", en: "Personal care", ar: "العناية الشخصية", emoji: "🧼", priority: "NORMAL", options: [
    item("mouth_care", "Mouth care", "العناية بالفم"), item("wash_face", "Wash face", "غسل الوجه"),
    item("brush_teeth", "Brush teeth", "تفريش الأسنان"), item("change_gown", "Change gown", "تغيير الملابس"),
    item("bedding_help", "Bedding help", "المساعدة في الفراش")
  ] },
  { id: "YES_NO", en: "Yes / No", ar: "نعم / لا", emoji: "✅", priority: "NORMAL", options: [
    item("yes", "Yes", "نعم"), item("no", "No", "لا")
  ] },
  { id: "OTHER", en: "Other", ar: "أخرى", emoji: "🗣️", priority: "NORMAL", options: [
    item("thank_you", "Thank you", "شكرًا"), item("please_wait", "Please wait", "انتظر من فضلك"),
    item("dont_understand", "I don't understand", "لا أفهم"), item("please_repeat", "Please repeat", "كرر من فضلك"),
    item("see_doctor", "See doctor", "مقابلة الطبيب"), item("hungry", "Hungry", "جائع")
  ] },
];
export const title = (name: { en: string; ar: string }, lang: Lang) => name[lang];
