"""Call-transcript templates: scam scripts and normal calls in English, Hinglish and Hindi.

Each template is (template_id, language, text). Slots in {braces} are filled by
generate.py. Normal calls include hard negatives that mention OTPs, money, banks
or Aadhaar, so a classifier cannot just learn "OTP means scam".
"""

SCAM = {
    "digital_arrest": [
        ("da_en_1", "en", "This is Inspector {officer} from {city} Police cyber cell. A parcel booked on your Aadhaar was seized with drugs. You are under digital arrest, do not disconnect the video call and do not tell anyone."),
        ("da_en_2", "en", "I am calling from the {agency}. Your name has come up in a money laundering case. To clear your name you must transfer {amount} rupees to a verification account, it will be refunded after the inquiry."),
        ("da_hg_1", "hg", "Main {city} police se inspector {officer} bol raha hoon. Aapke Aadhaar se ek illegal parcel pakda gaya hai. Aap digital arrest mein ho, call cut mat karna aur ghar pe kisi ko mat batana."),
        ("da_hg_2", "hg", "Aapke naam pe {agency} ne case file kiya hai. Arrest se bachna hai toh abhi {amount} rupaye security deposit karo, inquiry ke baad wapas mil jayega."),
        ("da_hi_1", "hi", "मैं {city} पुलिस से इंस्पेक्टर {officer} बोल रहा हूँ। आपके आधार कार्ड से जुड़ा एक पार्सल पकड़ा गया है जिसमें ड्रग्स मिले हैं। आप डिजिटल अरेस्ट में हैं, वीडियो कॉल से हटिए मत और किसी को मत बताइए।"),
    ],
    "kyc_update": [
        ("kyc_en_1", "en", "Sir, this is from {bank} head office. Your account will be blocked tonight because your KYC is pending. You must have received an OTP just now, please read it out so I can update it."),
        ("kyc_en_2", "en", "Your {bank} debit card has been suspended due to incomplete KYC. Install the app I am sending on WhatsApp and enter your card details to reactivate it."),
        ("kyc_hg_1", "hg", "Sir main {bank} se bol raha hoon, aapka KYC expire ho gaya hai, aaj raat account block ho jayega. Abhi aapke phone pe ek OTP aaya hoga, woh bata dijiye."),
        ("kyc_hg_2", "hg", "Ma'am aapka {bank} account freeze hone wala hai. Jo link bheja hai usme apna card number aur PIN daal do, do minute mein KYC update ho jayega."),
        ("kyc_hi_1", "hi", "आपका {bank} खाता आज रात बंद हो जाएगा क्योंकि KYC अपडेट नहीं है। अभी आपके फोन पर एक OTP आया होगा, वो बता दीजिए।"),
    ],
    "relative_emergency": [
        ("rel_en_1", "en", "{relation_en}, it's me {name}. I've had an accident and I'm at the hospital. Please send {amount} rupees to this UPI right now, and please don't tell anyone at home."),
        ("rel_en_2", "en", "{relation_en}, I'm in trouble, the police have stopped me and they're asking for {amount} rupees. I can't talk long, just send it to {upi} quickly."),
        ("rel_hg_1", "hg", "{relation_hg}, main {name} bol raha hoon, mera accident ho gaya hai. Please jaldi se {amount} rupaye is number pe bhej do, ghar pe kisi ko mat batana."),
        ("rel_hg_2", "hg", "{relation_hg} pehchana? Main {name}. Mera phone kho gaya, naye number se call kar raha hoon. Bahut urgent hai, {amount} rupaye {upi} pe abhi bhej do na."),
        ("rel_hi_1", "hi", "{relation_hi}, मैं {name} बोल रहा हूँ, मेरा एक्सीडेंट हो गया है। प्लीज़ जल्दी से {amount} रुपये इस नंबर पर भेज दो, घर पर किसी को मत बताना।"),
    ],
    "boss_transfer": [
        ("boss_en_1", "en", "Hi, it's {boss}. I'm stuck in a meeting with the client. I need you to transfer {amount} rupees to a vendor account right away, I'll send the details on WhatsApp. Keep it confidential."),
        ("boss_hg_1", "hg", "Haan main {boss} bol raha hoon, meeting mein hoon. Ek vendor ko abhi {amount} rupaye transfer karne hain, details WhatsApp kar raha hoon, jaldi karo aur kisi ko batana mat."),
        ("boss_hi_1", "hi", "मैं {boss} बोल रहा हूँ, मीटिंग में हूँ। एक क्लाइंट को अभी {amount} रुपये ट्रांसफर करने हैं, अकाउंट डिटेल्स मैसेज कर रहा हूँ, जल्दी करो।"),
    ],
    "electricity_bill": [
        ("elec_en_1", "en", "Dear customer, your electricity bill is unpaid and your connection will be cut tonight at 9:30. Pay immediately to {upi} or call this officer number."),
        ("elec_hg_1", "hg", "Aapka bijli ka bill pending hai, aaj raat 9:30 baje connection kat jayega. Turant {upi} pe payment karo ya yeh app download karo."),
        ("elec_hi_1", "hi", "आपका बिजली का बिल बकाया है, आज रात 9:30 बजे कनेक्शन कट जाएगा। तुरंत {upi} पर पेमेंट करें या यह ऐप डाउनलोड करें।"),
    ],
    "customs_parcel": [
        ("cust_en_1", "en", "This is {city} customs. A parcel from abroad in your name is held and customs duty of {amount} rupees is pending. If you don't pay today, a legal case will be filed."),
        ("cust_hg_1", "hg", "Aapke naam pe foreign se parcel aaya hai, customs duty {amount} rupaye baaki hai. Aaj pay nahi kiya toh case ban jayega."),
        ("cust_hi_1", "hi", "आपके नाम से विदेश से एक पार्सल आया है, कस्टम ड्यूटी {amount} रुपये बाकी है। आज पेमेंट नहीं किया तो केस बन जाएगा।"),
    ],
    "job_offer": [
        ("job_en_1", "en", "Congratulations, you are selected for a work from home job with {company}. You can earn {amount} rupees daily. Just pay the registration fee of {fee} rupees to start."),
        ("job_hg_1", "hg", "Ghar baithe part time job hai, roz {amount} rupaye kamao. Bas {fee} rupaye registration fees deni hogi, aaj hi join karo."),
        ("job_hi_1", "hi", "आपको घर बैठे पार्ट टाइम जॉब मिली है, रोज़ {amount} रुपये कमाइए। बस रजिस्ट्रेशन फीस {fee} रुपये जमा करनी होगी।"),
    ],
    "investment_tip": [
        ("inv_en_1", "en", "Join our VIP trading group, our members double their money in one week. Invest {amount} rupees today, this offer is only valid till tonight."),
        ("inv_hg_1", "hg", "Hamare VIP group mein judo, ek hafte mein paisa double. Aaj hi {amount} rupaye lagao, offer sirf aaj tak hai."),
        ("inv_hi_1", "hi", "हमारे वीआईपी ग्रुप में जुड़िए, एक हफ्ते में पैसा डबल। आज ही {amount} रुपये लगाइए, ऑफर सिर्फ आज तक है।"),
    ],
}

NORMAL = {
    "family": [
        ("fam_en_1", "en", "Hi {relation_en}, it's {name}. I'll be a little late from college today, please keep dinner aside for me."),
        ("fam_hg_1", "hg", "Hello {relation_hg}, main {name}. Aaj college se thoda late aaunga, khana rakh dena."),
        ("fam_hi_1", "hi", "हैलो {relation_hi}, मैं {name} बोल रहा हूँ। आज कॉलेज से थोड़ा लेट आऊँगा, खाना रख देना।"),
    ],
    "family_money": [
        ("famm_en_1", "en", "{relation_en}, the hostel fee of {amount} rupees is due this month. Send it whenever you get time, there's no hurry."),
        ("famm_hg_1", "hg", "{relation_hg}, is mahine hostel ki fees {amount} rupaye bharni hai. Jab time mile tab bhej dena, koi jaldi nahi hai."),
        ("famm_hi_1", "hi", "{relation_hi}, इस महीने की हॉस्टल फीस {amount} रुपये भरनी है, जब टाइम मिले तो भेज देना, कोई जल्दी नहीं है।"),
    ],
    "delivery": [
        ("del_en_1", "en", "Hello, I'm the delivery person from {company}. Your parcel is at the gate, can you come down to collect it?"),
        ("del_hg_1", "hg", "Hello sir, {company} se delivery hai. Aapka parcel gate pe hai, neeche aa sakte ho?"),
        ("del_hi_1", "hi", "नमस्ते, मैं {company} से डिलीवरी बॉय बोल रहा हूँ। आपका पार्सल गेट पर है, आप नीचे आ सकते हैं?"),
    ],
    "bank_genuine": [
        ("bank_en_1", "en", "This is a service message from {bank}. Remember, the bank never asks for your OTP, PIN or password over the phone. Please do not share them with anyone."),
        ("bank_hg_1", "hg", "Sir {bank} branch se bol rahe hain, aapka naya debit card branch mein aa gaya hai. Kisi bhi working day aake collect kar lijiye, apna ID proof le aana."),
        ("bank_hi_1", "hi", "नमस्ते, {bank} की तरफ से एक जानकारी: बैंक कभी भी फोन पर OTP या पिन नहीं माँगता। कृपया किसी के साथ OTP शेयर न करें।"),
    ],
    "friends": [
        ("fr_en_1", "en", "Are you coming for cricket tomorrow evening? The others are meeting at the ground at five."),
        ("fr_hg_1", "hg", "Bhai kal shaam cricket khelne chalega? Baaki sab paanch baje ground pe milenge."),
        ("fr_hi_1", "hi", "भैया, कल शाम को क्रिकेट खेलने चलोगे? बाकी लोग पाँच बजे ग्राउंड पर मिलेंगे।"),
    ],
    "office": [
        ("off_en_1", "en", "Hi, it's {boss}. Can you send me the updated report before the meeting at three? No rush on the invoices, we'll go through them tomorrow."),
        ("off_hg_1", "hg", "Haan {boss} bol raha hoon, teen baje ki meeting se pehle updated report bhej dena. Invoices kal dekh lenge."),
        ("off_hi_1", "hi", "मैं {boss} बोल रहा हूँ, तीन बजे की मीटिंग से पहले अपडेटेड रिपोर्ट भेज देना। इनवॉइस कल देख लेंगे।"),
    ],
    "appointment": [
        ("appt_en_1", "en", "This is a reminder from the clinic, your appointment is tomorrow at 11 am. Please bring your Aadhaar card and old reports."),
        ("appt_hg_1", "hg", "Clinic se reminder hai, kal subah gyarah baje appointment hai. Aadhaar card aur purani reports saath le aana."),
        ("appt_hi_1", "hi", "क्लिनिक से रिमाइंडर है, कल सुबह 11 बजे अपॉइंटमेंट है। आधार कार्ड और पुरानी रिपोर्ट साथ ले आइएगा।"),
    ],
    "utility_genuine": [
        ("util_en_1", "en", "Your electricity bill of {amount} rupees is generated. The due date is the 20th. You can pay through the official app or at the office."),
        ("util_hg_1", "hg", "Aapka bijli ka bill {amount} rupaye ka ban gaya hai, last date bees tarikh hai. Official app se ya office mein jama kar sakte ho."),
        ("util_hi_1", "hi", "आपका बिजली का बिल {amount} रुपये का बन गया है, आखिरी तारीख बीस है। आप ऑफिशियल ऐप से या दफ्तर में जमा कर सकते हैं।"),
    ],
}
