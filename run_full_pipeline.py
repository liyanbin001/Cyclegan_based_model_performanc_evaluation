import numpy as np
import os
import sys

# ����������������
from generate_all_defects import run_batch_generation
from data_organizer import organize_generated_data
from accuracy_evaluator import AccuracyEvaluator


def main():
    # ================= 1. �������������� =================
    SRC_NORM = './datasets/HXQZM_0_0.7/trainA/'
    TGT_NORM = './datasets/HXQZM_0_0.7/trainB/'
    INPUT_ROOT = './Auto_eval/dataset/HXQ_SPLIT/Stage0/test1/'
    CLASSIFIER_CKPT = './Auto_eval/models/best_model_stage0.pth'

    # DEFECTS = ['normal', 'inclusion', 'scratch', 'yashang', 'dirty']
    DEFECTS = ['normal' ]

    # ������np.arange(0.0, 0.0001, 0.1) ������������ [0.0]
    # Scale=0.0 ������������������������������������������ (Reconstruction)
    SCALES = np.arange(0.0, 0.0001, 0.1)

    # ================= 2. �������������� =================
    # ������������������ Stage ������������
    MASTER_LOG_FILE = 'results_gen/training_trend_summary1.txt'
    os.makedirs(os.path.dirname(MASTER_LOG_FILE), exist_ok=True)

    # �������� (����������)
    with open(MASTER_LOG_FILE, 'w') as f:
        f.write(f"{'Stage':<10}\t{'Scale':<10}\t{'Accuracy':<10}\n")
        f.write("-" * 40 + "\n")

    print(f"Master Summary Log initialized at: {MASTER_LOG_FILE}")

    # ================= 3. �������� Stage (5 -> 200) =================
    # range(5, 201, 5) ������ 200
    for stage in range(5, 201, 5):
        print(f"\n{'=' * 30}")
        print(f"Processing Stage: {stage}")
        print(f"{'=' * 30}")

        # --- A. ������������ ---
        GENERATOR_CKPT = f'checkpoints/HXQZM_0_0.7_cyclegan/{stage}_net_G_A.pth'

        # ������������������������������
        if not os.path.exists(GENERATOR_CKPT):
            print(f"[Skip] Checkpoint not found: {GENERATOR_CKPT}")
            continue

        # ������ Stage ������������������
        GEN_OUTPUT_ROOT = f'AutoEvalDataGen/HXQ_SPLIT/gen_0_to_0.700_{stage}_test1/'
        FINAL_TEST_ROOT = f'AutoEvalDataGen/HXQ_SPLIT/test_acc/test_0_to_0.700_{stage}_test1/'

        # ������ Stage ����������������������
        STAGE_RESULT_FILE = f'results_gen/details/accuracy_stage_{stage}_normal.txt'

        # --- B. Step 1: �������� ---
        # print(f">>> [Step 1] Generating Images...")
        # run_batch_generation(
        #     model_ckpt=GENERATOR_CKPT,
        #     src_norm_path=SRC_NORM,
        #     tgt_norm_path=TGT_NORM,
        #     input_root_dir=INPUT_ROOT,
        #     output_root_dir=GEN_OUTPUT_ROOT,
        #     defect_list=DEFECTS,
        #     scales=SCALES
        # )
        #
        # # --- C. Step 2: �������� ---
        # print(f">>> [Step 2] Organizing Directories...")
        # organize_generated_data(
        #     source_root=GEN_OUTPUT_ROOT,
        #     target_base=FINAL_TEST_ROOT,
        #     categories=DEFECTS
        # )

        # --- D. Step 3: ���������� ---
        print(f">>> [Step 3] Evaluating Accuracy...")
        evaluator = AccuracyEvaluator(
            model_path=CLASSIFIER_CKPT,
            num_classes=1,
            # num_classes=len(DEFECTS),

            device='cuda'
        )
        # �������������� Stage ���������� STAGE_RESULT_FILE
        evaluator.run_batch_evaluation(
            base_test_dir=FINAL_TEST_ROOT,
            output_file=STAGE_RESULT_FILE,
            scales=SCALES
        )

        # --- E. Step 4: ���������������������� ---
        try:
            # ����������������������
            with open(STAGE_RESULT_FILE, 'r') as f:
                lines = f.readlines()

            # ����������������������
            # ��������������: Parameter | Accuracy ...
            for line in lines:
                parts = line.strip().split()
                # ������������������������������ Scale ����
                if len(parts) >= 2 and parts[0].replace('.', '', 1).isdigit():
                    scale_val = parts[0]
                    acc_val = parts[1]

                    # ����������������������
                    with open(MASTER_LOG_FILE, 'a') as master:
                        master.write(f"{stage:<10}\t{scale_val:<10}\t{acc_val:<10}\n")

                    print(f"   [Recorded] Stage {stage} | Scale {scale_val} | Acc {acc_val}")

        except Exception as e:
            print(f"   [Error] Failed to update master log: {e}")

    print("\n" + "=" * 30)
    print(f"All Stages Completed.")
    print(f"Check final summary at: {os.path.abspath(MASTER_LOG_FILE)}")
    print("=" * 30)


if __name__ == '__main__':
    main()