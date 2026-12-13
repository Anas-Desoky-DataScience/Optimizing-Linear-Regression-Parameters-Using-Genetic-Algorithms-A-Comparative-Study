# مشروع تحسين معاملات Linear Regression باستخدام Genetic Algorithm

## 1. هدف المشروع

المشروع يقارن بين أربع طرق لتقدير معاملات نموذج Linear Regression مع استخدام **نفس دالة التكلفة ونفس معامل L2 Regularization**:

1. **Batch Gradient Descent (Own Implementation):** تنفيذك الأصلي بعد إضافة فحوصات الأبعاد، reproducibility، وتسجيل Cost History.
2. **Genetic Algorithm From Scratch:** بناء Real-coded GA باستخدام NumPy دون مكتبة Genetic Algorithms.
3. **Genetic Algorithm Using PyGAD:** استخدام مكتبة جاهزة مع Custom Operators قريبة من Operators التنفيذ اليدوي.
4. **Scikit-learn Ridge Regression:** Baseline تقليدي يستخدم L2 Regularization.

لن نستخدم Normal Equation؛ لأنها ليست ضمن تنفيذك الحالي وليست ضرورية للمقارنة المطلوبة.

## 2. دالة التكلفة المشتركة

\[
J(w,b)=\frac{1}{2m}\left[\sum_{i=1}^{m}(x_i^T w+b-y_i)^2+\alpha\sum_{j=1}^{n}w_j^2\right]
\]

الـ Bias لا يدخل في Regularization. استخدام `Ridge(alpha=alpha, fit_intercept=True)` يعطي نفس نقطة الحد الأدنى لهذه الدالة؛ لأن ضرب الـ Objective كله في ثابت موجب لا يغير موقع الحل الأمثل.

## 3. Encoding وGenetic Operators

كل Chromosome يمثل نموذجًا كاملًا:

```text
[bias, weight_1, weight_2, ..., weight_n]
```

- **Encoding:** Real-valued.
- **Selection:** Tournament Selection.
- **Crossover:** BLX-alpha.
- **Mutation:** Gaussian Mutation مع تقليل تدريجي لحجم التغيير.
- **Replacement:** Elitism.
- **Termination:** عدد Generations ثابت لتسهيل المقارنة.

في PyGAD، الـ Fitness API مبني على Maximization، لذلك نحول الـ Cost إلى قيمة Fitness أعلى كلما انخفضت التكلفة:

\[
Fitness=\frac{1}{1+J}
\]

ويستخدم PyGAD Custom Crossover وCustom Mutation حتى نقارب Operators التنفيذ من الصفر. راجع الروابط الرسمية في نهاية الملف.

## 4. Datasets

- **Synthetic Regression:** بيانات نصنعها محليًا من معاملات معروفة؛ وبالتالي يمكن تقييم استرجاع الـ True Coefficients.
- **Diabetes:** Dataset جاهزة داخل Scikit-learn، ولا تحتاج إلى تنزيل من الإنترنت.

يتم عمل Standardization للـ Features والـ Target. يتم Fit للـ Scalers على Training Set فقط لتجنب Data Leakage، ثم تُعاد Predictions إلى مقياس الـ Target الأصلي قبل حساب Test Metrics.

## 5. التثبيت

يفضل Python 3.10 أو أحدث.

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\\Scripts\\activate     # Windows
pip install -r requirements.txt
```

## 6. تشغيل المشروع كاملًا

من داخل مجلد المشروع:

```bash
python run_project.py
```

تشغيل سريع للاختبار:

```bash
python run_project.py --runs 2 --population 50 --generations 80
```

لو PyGAD غير مثبت مؤقتًا، شغّل باقي الطرق:

```bash
python run_project.py --skip-pygad
```

يمكن تغيير عدد التجارب وحجم Population وعدد Generations:

```bash
python run_project.py --runs 10 --population 120 --generations 400
```

## 7. تحليل حساسية GA (اختياري لكنه مهم للمناقشة)

لتقييم تأثير GA hyperparameters، يوجد سكربت منفصل يغيّر عاملًا واحدًا في كل مرة:

- Population Size
- Mutation Probability
- Crossover Probability
- Number of Generations

تشغيل التجربة الكاملة:

```bash
python run_sensitivity.py --dataset synthetic --runs 2
```

تشغيل سريع لاختبار السكربت:

```bash
python run_sensitivity.py --dataset synthetic --runs 1 --quick
```

النتائج والرسومات تحفظ في `results/sensitivity/`. لا تختَر إعدادات GA بناءً على Test Set وحدها؛ استخدم Training/Validation analysis ثم اعرض Test Set كتقييم نهائي.

## 8. الملفات الناتجة

- `results/run_results.csv`: نتائج كل Run على حدة.
- `results/summary_results.csv`: متوسط النتائج والانحراف المعياري.
- `results/synthetic_parameter_recovery.csv`: معاملات كل Run ومقارنتها بالمعاملات الحقيقية للـ Synthetic Dataset.
- `results/synthetic_parameter_recovery_summary.csv`: متوسط أخطاء استرجاع المعاملات.
- `results/sensitivity/`: نتائج تحليل تأثير GA hyperparameters عند تشغيل `run_sensitivity.py`.
- `results/convergence_synthetic.png`: Convergence Curve للبيانات الاصطناعية.
- `results/convergence_diabetes.png`: Convergence Curve للـ Diabetes Dataset.
- `results/EXECUTION_STATUS.md`: يوضح أي الطرق تم تشغيلها فعليًا في هذه النسخة.

## 9. الاختبارات

```bash
pytest -q
```

الاختبارات تشمل:
- التحقق من Cost وGradients بقيم محسوبة يدويًا.
- Finite-Difference Gradient Check.
- اختبار تعلم علاقة خطية بسيطة معروفة.
- اختبار أشكال البيانات ومنع خطأ Broadcasting.
- اختبار حدود GA وReproducibility وتحسن أفضل حل.
- اختبار PyGAD يتم تخطيه تلقائيًا إذا لم تكن المكتبة مثبتة.

## 10. بروتوكول المقارنة العادلة

- نفس Train/Test Split ونفس Preprocessing لكل الطرق.
- نفس قيمة `alpha` ونفس Training Objective.
- نفس Initial Population بين Scratch GA وPyGAD داخل كل Run.
- عدة Random Seeds لقياس تذبذب GA.
- المقارنة باستخدام Test MSE وRMSE وMAE وR²، إضافة إلى Training Cost وExecution Time وObjective Evaluations.
- Convergence plots تستخدم عدد Objective Evaluations على المحور الأفقي بدلًا من مقارنة Generation مباشرة بعدد Epochs.

لا يكفي أن تكون Training Cost أقل؛ لذلك يتم تقييم التعميم على Test Set منفصلة.

## 11. التفسير العلمي المتوقع

Linear Regression مع L2 Regularization مسألة Convex Optimization. لذلك من الطبيعي أن تكون Gradient-based methods وRidge أكثر كفاءة من GA في هذه المسألة. الهدف هو تقييم قدرة GA على الاقتراب من الحل التقليدي، مع قياس كلفة البحث والاستقرار، وليس افتراض أن GA يجب أن يتفوق.

## 12. مراجع التنفيذ

- PyGAD API: https://pygad.readthedocs.io/en/latest/pygad.html
- PyGAD Custom Operators: https://pygad.readthedocs.io/en/latest/user_defined_operators.html
- PyGAD Reproducibility: https://pygad.readthedocs.io/en/latest/generations.html
- Scikit-learn Ridge: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
- Course material: *AI Lab (Soft Computing), Genetic Algorithms* (the supplied course PDF).
# Optimizing-Linear-Regression-Parameters-Using-Genetic-Algorithms-A-Comparative-Study
