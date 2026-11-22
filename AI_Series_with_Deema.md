
# 🤖 AI Series with Deema (#AI_With_Deema)

> سلسلة تعليمية مبسّطة تم تقديمها لمجتمع **بايت بلوم (ByteBloom)**، تهدف إلى تفكيك مفاهيم الذكاء الاصطناعي من الأساس النظري وصولاً إلى التعلّم الآلي (Machine Learning) والنماذج التوليدية بأسلوب هندسي واقعي وشيّق.

---

## 📌 الفهرس (Table of Contents)
1. [المقدمة: ما هو الـ AI والأنظمة المتعددة (Multi-Agent Systems)](#1-المقدمة-ما-هو-الـ-ai-والأنظمة-المتعددة-multi-agent-systems)
2. [المجالات الأساسية للذكاء الاصطناعي](#2-المجالات-الأساسية-للذكاء-الاصطناعي)
3. [حل المشكلات ومفهوم الـ Agent](#3-حل-المشكلات-ومفهوم-الـ-agent)
4. [خوارزميات البحث وحساب التكلفة (Search & Cost)](#4-خوارزميات-البحث-وحساب-التكلفة-search--cost)
5. [تمثيل المعرفة والاستنتاج المنطقي (Knowledge-Based Agents)](#5-تمثيل-المعرفة-والاستنتاج-المنطقي-knowledge-based-agents)
6. [التعامل مع الشك والاحتمالات (Uncertainty in AI)](#6-التعامل-مع-الشك-والاحتمالات-uncertainty-in-ai)
7. [مدخل إلى التعلّم الآلي (Machine Learning Fundamentals)](#7-مدخل-إلى-التعلّم-الآلي-machine-learning-fundamentals)
8. [الأنواع الأساسية للـ Machine Learning](#8-الأنواع-الأساسية-للـ-machine-learning)
9. [نماذج وخوارزميات كلاسيكية في الـ ML](#9-نماذج-وخوارزميات-كلاسيكية-في-الـ-ml)
10. [رحلة الطلب داخل نماذج الـ AI (Under the Hood of LLMs)](#10-رحلة-الطلب-داخل-نماذج-الـ-ai-under-the-hood-of-llms)

---

## 1. المقدمة: ما هو الـ AI والأنظمة المتعددة (Multi-Agent Systems)

### الـ Multi-Agent Systems
Did you know that when **DeepSeek** was first released, it performed surprisingly well because it used a multi-agent architecture?  
يعني بدل ما يكون في Agent واحد يفكّر بكل شيء مثل ChatGPT، كان يعتمد على عدة Agents، وكل واحد منهم متخصص بجزء معيّن من المهمة... وهذا خلاه أسرع، أدق، ويحل المشاكل بطريقة أقرب للتفكير الجماعي.
$$\text{Multi-Agent} = \text{Multiple minds working together} \rightarrow \text{Better performance!}$$

**أبرز التطبيقات الحقيقية:**
- Google DeepMind – AlphaGo / AlphaZero
- Autonomous Driving Systems (Tesla, Waymo)
- Multi-Agent Reinforcement Learning (MARL)
- OpenAI Five (Dota 2)
- Swarm Intelligence Systems (Robotics & Drones)

> **مثال تسلا:** سيارة تسلا بالقيادة الذاتية واجهت موقفاً لاختيار مسار حرج: إما الاصطدام بحائط أو إيذاء إنسان في الطريق، واختارت الاصطدام بالحائط لتفادي إيذاء الإنسان؛ مما شكل نموذجاً عملياً ملهماً للـ Multi-Agent في المركبات الذاتية القيادة.

### ببساطة.. ما هو الـ AI؟
الـ AI هو إنّا نخلي الـ machine تتعلم من الـ data، تفهم الـ environment، وتعرف تاخذ قرار يحل مشكلة معيّنة… ومع الوقت بتراكم experience وبتصير أذكى.  
نراه يومياً في: *Writing suggestions, Google Maps, Face recognition, Spam detection*.

---

## 2. المجالات الأساسية للذكاء الاصطناعي

يتعامل الـ AI مع ستة مجالات رئيسية:
- **Search:** كيف يبحث الـ AI عن حل بطريقة step-by-step ليصل لأفضل نتيجة.
- **Knowledge:** تخزين المعلومات والمعرفة عند الآلة لتستنتج الـ action الصحيح.
- **Uncertainty:** كيف يقرر الـ AI عند الشك وعدم اليقين.
- **Optimization:** اختيار الخيار الأفضل من بين عدة خيارات متاحة.
- **Machine Learning:** تحسين سلوك وذكاء الآلة بناءً على تراكم البيانات والتجارب.
- **Neural Networks:** محاكاة طريقة عمل دماغ الإنسان لاستخراج الأنماط، وهي أساس الـ Deep Learning.

---

## 3. حل المشكلات ومفهوم الـ Agent

### حل المشكلات (Problem Solving & Navigation)
- **Problem Solving:** إيجاد حل لمشكلة بخطوات منطقية واضحة (كحل الألغاز أو الـ Sliding Puzzle).
- **Navigation:** مثل أنظمة الـ GPS لتحديد أفضل طريق وتجنب العوائق وفق معطيات البيئة.

### مفهوم الـ Agent
الـ Agent هو "العقل" الذي ندرّبه؛ يفهم البيئة المحيطة به، يعرف حالته الحالية (**Current State**)، ويتخذ القرار المناسب (**Action**).

```text
       ┌──────────────┐
       │ Environment  │
       └──────┬───────┘
  Perception  │   ▲  Action
              ▼   │
       ┌──────────────┐
       │    Agent     │
       └──────────────┘
```

- الـ Agent يدور في حلقة مستمرة: كل Action ينقله إلى State جديدة.
- **أنواعه:**
  1. **Simple Agent:** يتصرف بناءً على المعلومات المباشرة التي أمامه.
  2. **Agent with Experience:** تتراكم لديه الخبرة من البيانات وتتحسن قراراته (أساس الـ Recommender Systems).

### أركان فضاء الحالة (State Space):
1. **Initial State:** نقطة البداية.
2. **Actions:** الحركات المتاحة.
3. **Transition Model:** يوضح كيف ينقلنا كل Action من حالة لأخرى.
4. **Goal Test:** التحقق المستمر عند كل حالة: *هل وصلنا للهدف؟*
5. **Path Cost:** حساب كلفة المسار لاختيار الحل الأمثل.

---

## 4. خوارزميات البحث وحساب التكلفة (Search & Cost)

### ما هو الـ Cost؟
هو المعيار الذي نحدده للـ Agent ليقيس كلفة المسار (مسافة، زمن، استهلاك طاقة) داخل الـ **Cost Function**.

### الهيوستك (Heuristic $h(n)$)
هو "تقدير ذكي" لمدى قرب العقدة الحالية من الهدف لتوجيه البحث بدقة وتفادي المسارات العشوائية.

### مقارنة الخوارزميات:
- **Greedy Best-First Search:** تعتمد على التقدير $h(n)$ فقط؛ تتجه دائماً للعقدة التي تبدو أقرب للهدف. سريعة، لكنها لا تضمن المسار الأفضل دائماً.
- **A\* Search:** الخوارزمية الأدق، تجمع بين الكلفة الفعلية والتقدير المستقبلي:
  $$f(n) = g(n) + h(n)$$
  - $g(n)$: الكلفة الفعلية المقطوعة من البداية.
  - $h(n)$: التقدير المتبقي للوصول للهدف.
  - تعطي أفضل مسار إذا كان الهيوستك *Admissible* (لا يبالغ في التقدير).

---

## 5. تمثيل المعرفة والاستنتاج المنطقي (Knowledge-Based Agents)

الهدف: استنتاج معلومات وقرارات جديدة دون الحاجة للبحث من الصفر عبر:
- **Memory (Facts):** تخزين الحقائق.
- **Rules:** قوانين يسير عليها النظام.
- **Reasoning Logic:** ربط الحقائق بالقوانين لاستخراج النتائج.

### التمثيل المنطقي (Propositional Logic):
تُصاغ المعرفة على شكل جمل خبرية (**Sentences**) تحمل قيمة (`True` أو `False`) باستخدام الروابط:
- `NOT` ($\neg$)
- `AND` ($\wedge$)
- `OR` ($\vee$)
- `Implication` ($\rightarrow$)
- `Biconditional` ($\leftrightarrow$)

**المفاهيم الأربعة الأساسية للتفكير:**
1. **Model:** حالة محتملة من حالات العالم.
2. **Knowledge Base (KB):** مجمع الحقائق والقواعد.
3. **Inference:** عملية الاستنتاج.
4. **Entailment:** حتمية صحة النتيجة في جميع الحالات.

> **مثال من الأمن السيبراني (Cybersecurity):**  
> القاعدة: `Malware Detected` $\rightarrow$ `Block = True`.  
> الحقيقة: النظام رصد برمجية خبيثة فعلياً.  
> الاستنتاج التلقائي للـ Agent: تنفيذ الحظر مباشرة `Block = True` بالمنطق وليس بالبحث.

---

## 6. التعامل مع الشك والاحتمالات (Uncertainty in AI)

عندما لا تكون المعطيات مؤكدة بنسبة 100%، تلجأ الآلة للاحتمالات:

- **Uniform Distribution:** عندما تكون جميع النتائج متساوية الفرص (حجر نرد عادل $\rightarrow P = 1/6$).
- **Unconditional Probability:** احتمال وقوع الحدث دون أي شروط مسبقة (مثل $P(\text{sum}=12)$).
- **Conditional Probability $P(A \mid B)$:** احتمال حدوث $A$ بشرط تحقق $B$؛ تقلص مساحة البحث بناءً على المعطيات الجديدة:
  $$P(A \mid B) = \frac{P(A \cap B)}{P(B)}$$
- **Joint Probability:** احتمال حدوث حدثين معاً (مثال: احتمال أن يكون الإيميل `Spam` ويحتوي على `رابط مشبوه` في نفس الوقت).
- **Independence:** استقلال الأحداث؛ معرفة نتيجة أحدهما لا تغيّر احتمال الآخر (مثل رمي حجرَي نرد مستقلين).
- **قاعدة بايز (Bayes’ Rule):** تحديث التوقعات عند وصول أدلة جديدة (مثل تعديل تشخيص الطبيب بعد ظهور نتيجة التحليل، أو تحديث فلتر الـ Spam عند رصد كلمات معينة).

---

## 7. مدخل إلى التعلّم الآلي (Machine Learning Fundamentals)

بدلاً من البرمجة الصريحة والمقيدة (**Explicit Programming**) بكتابة كل قاعدة يدوياً:
$$\text{Data} + \text{Answers} \xrightarrow{\text{Machine Learning}} \text{Rules & Patterns}$$

- الآلة تُعطى أمثلة، وتستنتج القواعد بنفسها.
- النموذج يتعلم من الأخطاء كما يتعلم البشر؛ فالخطأ في الـ ML هو فرصة لتحديث الأوزان وتحسين الأداء مستقبلاً.
- معيار الموديل الناجح هو قدرته على **التعميم (Generalization)** على بيانات جديدة لم يرها من قبل (**Unseen Data**).

---

## 8. الأنواع الأساسية للـ Machine Learning

```text
                  ┌──────────────────────┐
                  │   Machine Learning   │
                  └──────────┬───────────┘
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   Supervised    │ │  Unsupervised   │ │  Reinforcement  │
│    Learning     │ │    Learning     │ │    Learning     │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                   │                   │
  Task Driven         Data Driven         Learning from
  (Regression /       (Clustering /       mistakes &
  Classification)      Patterns)          Rewards
```

1. **Supervised Learning (التعلّم الموجّه):**
   - يتعلّم بوجود "معلّم"؛ البيانات تحتوي على مدخلات وإجابات صحيحة (`Labels`).
   - ينقسم إلى:
     - **Classification:** توقع فئات محددة (مثل: `Spam` vs `Not Spam`).
     - **Regression:** توقع قيم رقمية مستمرة (مثل: أسعار العقارات أو أوقات الوصول).
2. **Unsupervised Learning (التعلّم غير الموجّه):**
   - يتعلّم دون معلّم؛ لا توجد إجابات مسبقة (`No Labels`).
   - يبحث الموديل عن الأنماط والتجمعات بنفسه (مثل: خوارزميات التوصية في Reels وتجميع المستخدمين حسب الاهتمامات).
3. **Reinforcement Learning (التعلّم التعزيزي):**
   - يتعلّم بالتجربة والخطأ داخل بيئة تفاعلية بناءً على المكافأة والجزاء (**Reward & Penalty**).
   - مثال: روبوت التنظيف الذكي الذي يكتشف أفضل مسار مع الحركة، أو برمجيات الألعاب.

---

## 9. نماذج وخوارزميات كلاسيكية في الـ ML

- **k-Nearest Neighbors (k-NN):**  
  موديل كسول لا يتدرب مسبقاً؛ بل يخزن البيانات ويصنف أي عنصر جديد بناءً على تصنيف أقرب $k$ جيران له.  
  *(تشبيه: لو وقفتِ في مركز تجاري ولم تعرفي نوع متجر معين، تسألين أقرب 3 متاجر حوله).*
- **Perceptron:**  
  وحدة بناء الشبكات العصبية؛ يتعلم حصراً من أخطائه، ومع كل خطأ يعدّل الأوزان ليفصل بين الفئات بخط مستقيم.  
  *(تشبيه: لاعب رياضي يصحح له المدرب حركته مع كل تكرار فيصبح أقوى).*
- **Decision Trees (أشجار القرار):**  
  تفكير تسلسلي منطقي مبني على تفرعات `if / else` للوصول لقرار نهائي.  
  *(تشبيه: موظف بنك يسألك بالترتيب عن الدخل، العمر، والالتزامات ليقرر منح القرض من عدمه).*

---

## 10. رحلة الطلب داخل نماذج الـ AI (Under the Hood of LLMs)

كيف يسافر الأمر من ضغطة زر المستخدم إلى إجابة نموذج مثل ChatGPT؟

```text
[User Keyboard Input]
        ↓
[Browser]
        ↓
[Convert to Network Packets]
        ↓
[Local Network (Wi-Fi / Router)]
        ↓
[ISP – Internet Provider]
        ↓
[Global Internet Backbone]
        ↓
[AI Cloud Server]
        ↓
[Tokenization → Convert words to numbers]
        ↓
[Embedding → Convert numbers to high-dimensional vectors]
        ↓
[Model Processing → Attention Mechanism, Weights, Probabilities]
        ↓
[Generate Answer Tokens]
        ↓
[Detokenization → Convert Tokens back to Words]
        ↓
[Server Packs Response into Network Packets]
        ↓
[Internet Backbone → ISP → Local Router]
        ↓
[Browser Receives Response]
        ↓
[Display Answer to User Screen]
```

---

### 💡 نصيحة للتعامل مع الـ Prompt:
> عند التعامل مع أي نموذج ذكاء اصطناعي، تجنّبي الاختصار المخل؛ وضّحي السياق والتفاصيل كاملة. النماذج الحسابية تصبح أكثر دقة كلما كان الـ Prompt واضحاً، دقيقاً، ومباشراً.

---
**Prepared with passion by:** Deema Mohammed AL-Maqadma  
**Community:** ByteBloom  
**Hashtags:** `#AI_With_Deema` | `#MachineLearning` | `#ByteBloom`
```
