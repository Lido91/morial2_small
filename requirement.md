Linear Probe across all benchmark datasets; Please use Accuracy, Precision, Recall, Macro-F1 for Evaluation Metrics; Use First 90% percent of subjects for This tasks(left will be used for out of distribution evaluation); In D


Fine Tune Whole model across all benchmark datasets; Please use Accuracy, Precision, Recall, Macro-F1 for Evaluation Metrics; Use First 85% percent of subjects for This tasks;

Zero-Shot Cross-Subject Generalization across all benchmark datasets; Please use Accuracy, Precision, Recall, Macro-F1 for Evaluation Metrics; Use the finetuned model with First 85% percent of subjects' data and then do the Zero-Shot Cross-Subject Generalization with left 15% percent of subjects' data for This tasks;

Few-Shot Cross-Subject Generalization across all benchmark datasets; Please use Accuracy, Precision, Recall, Macro-F1 for Evaluation Metrics; Use the finetuned model with First 90% percent of subjects' data and then fine-tune with five samples from the  left 90% percent of subjects' data for this task;

Original information in the mail:
Part 3: The 3 Core Experiments & Dual-Track Training For every experiment below, we must run both Linear Probing (LP) (freezing the backbone to test representation quality) and Full Fine-Tuning (FFT) (unfreezing all weights to test adaptation capacity).
Exp 1: In-Distribution (ID) Baseline: Concatenate the train_emg.npy files from ALL subjects in Pool A into one massive training set.
Train both ID-LP and ID-FFT models, then evaluate on Pool A's combined test sets.
Exp 2: Zero-Shot OOD Generalization: Take the trained ID-LP and ID-FFT models and test them directly on Pool B's test sets. No additional training/adaptation is allowed here.
Exp 3: Few-Shot OOD Adaptation: For each individual subject in Pool B, use a small portion (5 samples per class) of their specific train_emg.npy to adapt the base models.
Test the adapted Few-shot LP and Few-shot FFT models on that specific subject's test_emg.npy.
