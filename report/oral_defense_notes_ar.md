# ملاحظات فهم المشروع والمناقشة الشفهية

## 1. ما المشكلة التي يحلها المشروع؟

نحن لا نستخدم GA للتنبؤ مباشرةً. نحن نستخدم GA كـ **Optimizer** للبحث عن معاملات نموذج Linear Regression: الـ Bias والـ Weights. بعد إيجاد المعاملات، النموذج نفسه يحسب التوقعات بالمعادلة الخطية.

## 2. ما هو الـ Chromosome؟

لو عندنا `n` Features، يكون طول الـ Chromosome هو `n + 1`:

```text
[bias, w1, w2, ..., wn]
```

كل Gene يمثل معاملًا واحدًا في نموذج Linear Regression. اخترنا Real-valued Encoding لأن المعاملات أعداد حقيقية وليست قرارات ثنائية.

## 3. ما الـ Fitness Function؟

المشكلة أصلًا Minimization؛ نريد أقل Regularized Cost:

\[
J(w,b)=\frac{1}{2m}\left[\sum_{i=1}^{m}(\hat y_i-y_i)^2+\alpha\sum_{j=1}^{n}w_j^2\right]
\]

أما PyGAD فيتعامل مع Fitness أعلى باعتباره أفضل؛ لذلك نحول التكلفة إلى:

\[
Fitness=\frac{1}{1+J}
\]

هذه دالة Monotonic: كلما قلت `J` زادت Fitness.

## 4. لماذا لا نعمل Regularization للـ Bias؟

لأن هذا هو تعريف L2 objective المستخدم في كود Linear Regression الحالي وفي Scikit-learn Ridge عند `fit_intercept=True`. الـ Regularization يطبق على معاملات الـ Features فقط.

## 5. ما Genetic Operators المستخدمة؟

- **Tournament Selection:** نختار مجموعة صغيرة عشوائيًا، ثم نأخذ أفضل فرد منها حسب أقل Cost.
- **BLX-alpha Crossover:** ينتج قيمًا حقيقية جديدة من نطاق حول قيمتي الوالدين، بدل نسخ أجزاء من Binary Chromosomes.
- **Gaussian Mutation:** يضيف تغييرًا عشوائيًا طبيعيًا لبعض الجينات، مع تقليل حجم التغيير تدريجيًا عبر الأجيال.
- **Elitism:** ينقل أفضل فردين كما هما إلى الجيل التالي حتى لا نفقد أفضل حل وصلنا إليه.

## 6. لماذا نستخدم Ridge Regression للمقارنة؟

لأن كودنا يستخدم L2 Regularization. Scikit-learn Ridge يستخدم نفس نوع العقوبة. ومع استخدام نفس `alpha` وعدم معاقبة Intercept، تكون نقطة الحل المثلى متطابقة رياضيًا، مع اختلاف طريقة الوصول إليها.

## 7. لماذا لا نتوقع أن GA يفوز؟

لأن Linear Regression مع L2 Regularization مسألة Convex Optimization. Gradient Descent وRidge يستفيدان من بنية رياضية واضحة، بينما GA بحث عشوائي/تطوري يحتاج تقييم عدد كبير من المرشحين. لذلك ندرس هل يستطيع الاقتراب من الحل، وما تكلفة ذلك.

## 8. لماذا نستخدم Synthetic Dataset؟

لأننا نعرف المعاملات التي ولّدت البيانات مسبقًا:

```text
bias = 5
weights = [3, -2, 4, 1.5, -3.5]
```

وبالتالي يمكننا قياس Parameter Recovery، بالإضافة إلى Test Error.

## 9. لماذا نستخدم Diabetes Dataset؟

للتأكد من أن التجربة لا تقتصر على بيانات اصطناعية سهلة، بل نختبر على بيانات Regression حقيقية متاحة ضمن Scikit-learn.

## 10. لماذا نعمل Standardization؟

لتقريب مقاييس Features المختلفة إلى نطاق متقارب، ما يساعد Gradient Descent والبحث العددي. يتم Fit للـ Scalers على Training Set فقط لتجنب Data Leakage. نحول Predictions مرة أخرى إلى مقياس Target الأصلي قبل حساب Test Metrics.

## 11. كيف نضمن عدالة المقارنة؟

- نفس تقسيم البيانات.
- نفس Standardization.
- نفس Cost Function و`alpha`.
- نفس Initial Population بين تنفيذي GA في كل Run.
- عدة Random Seeds.
- قياس Test Metrics ووقت التنفيذ وعدد Objective Evaluations.

## 12. أسئلة متوقعة

1. لماذا اخترت Real-valued Encoding؟
2. ما الفرق بين Genotype وPhenotype في هذا المشروع؟
3. لماذا نحتاج Fitness Function إذا كان عندنا Cost Function؟
4. لماذا لا يمكن استخدام Binary Single-point Crossover هنا؟
5. كيف يعمل Tournament Selection؟
6. ما فائدة Elitism؟
7. ما تأثير Mutation Probability؟
8. لماذا نخفض Mutation Scale مع مرور الأجيال؟
9. لماذا PyGAD يحتاج تحويل Cost إلى Fitness؟
10. لماذا Ridge Baseline مناسب؟
11. كيف منعت Data Leakage؟
12. لماذا قد تكون GA أبطأ من Gradient Descent في هذه المسألة؟
13. ما الفرق بين Training Objective وTest MSE؟
14. لماذا نكرر GA باستخدام أكثر من Random Seed؟
15. هل GA يضمن الوصول إلى Global Optimum؟ ولماذا؟
