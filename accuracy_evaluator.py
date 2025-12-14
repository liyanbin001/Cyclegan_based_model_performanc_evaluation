# -*- coding: utf-8 -*-
import torch
from torchvision import models, transforms
from PIL import Image
import os
import sys
import numpy as np


class AccuracyEvaluator:
    def __init__(self, model_path, num_classes=5, img_height=256, img_width=512, device='cuda'):
        """
        ������������������������������������
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_classes = num_classes

        # 1. ����������
        self.transform = transforms.Compose([
            transforms.Resize((img_height, img_width)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # 2. ������������ (ResNet18)
        print(f"[Evaluator] Initializing model...")
        self.model = models.resnet18(pretrained=False)
        num_ftrs = self.model.fc.in_features
        self.model.fc = torch.nn.Linear(num_ftrs, num_classes)

        # 3. ��������
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        print(f"[Evaluator] Loading weights from {model_path}...")
        try:
            state_dict = torch.load(model_path, map_location=self.device)

            # �������� DataParallel (module.����) ������������������
            if list(state_dict.keys())[0].startswith('module.'):
                state_dict = {k[7:]: v for k, v in state_dict.items()}

            self.model.load_state_dict(state_dict)
        except Exception as e:
            print(f"[Error] Failed to load model weights: {e}")
            sys.exit(1)

        self.model = self.model.to(self.device)
        self.model.eval()

    def evaluate_single_directory(self, target_dir):
        """
        ����������������������������������
        �������������������������������������� (ImageFolder ����)��
        """
        if not os.path.exists(target_dir):
            return None  # ��������������

        # ������������ (��������)���������������������� PyTorch ImageFolder ������
        class_names = sorted(
            [d for d in os.listdir(target_dir) if os.path.isdir(os.path.join(target_dir, d))]
        )

        if not class_names:
            print(f"   [Warning] No class folders found in {target_dir}")
            return 0, 0, 0.0  # correct, total, acc

        group_correct = 0
        group_total = 0
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

        # ��������
        for root, dirs, files in os.walk(target_dir):
            for filename in files:
                if filename.lower().endswith(valid_extensions):
                    img_path = os.path.join(root, filename)
                    true_label = os.path.basename(root)  # ����������������

                    try:
                        # ������������
                        image = Image.open(img_path).convert('RGB')
                        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

                        # ����
                        with torch.no_grad():
                            outputs = self.model(input_tensor)
                            probabilities = torch.nn.functional.softmax(outputs, dim=1)
                            _, predicted_idx = torch.max(probabilities, 1)

                            # ����������������
                            idx = predicted_idx.item()
                            if idx < len(class_names):
                                pred_class = class_names[idx]
                            else:
                                pred_class = "Error"

                        # ����
                        if true_label == pred_class:
                            group_correct += 1
                        group_total += 1

                    except Exception as e:
                        print(f"   [Error] Reading {filename}: {e}")

        accuracy = (group_correct / group_total) if group_total > 0 else 0.0
        return group_correct, group_total, accuracy

    def run_batch_evaluation(self, base_test_dir, output_file, scales=None):
        """
        ������������ Scale ����������������������������
        ����: base_test_dir/scale_value/class_name/image.bmp
        """
        if scales is None:
            scales = np.arange(-1.2, 1.2001, 0.1)

        print(f"=" * 60)
        print(f"Batch Evaluation Started")
        print(f"Input Dir: {base_test_dir}")
        print(f"Output File: {output_file}")
        print(f"=" * 60)

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            # ��������
            f.write(f"{'Parameter':<15}\t{'Accuracy':<10}\t{'Correct'}\t{'Total'}\n")
            f.write("-" * 60 + "\n")

            for scale in scales:
                scale_val = float(scale)
                val_str = f"{scale_val:.3f}"

                # �������� Scale ������
                current_test_dir = os.path.join(base_test_dir, val_str)

                print(f"Evaluating Scale: {val_str} ...", end=" ", flush=True)

                # ��������������
                result = self.evaluate_single_directory(current_test_dir)

                if result is None:
                    print(f"[Skip] Dir not found.")
                    continue

                correct, total, acc = result

                if total > 0:
                    print(f"-> Acc: {acc:.2%} ({correct}/{total})")
                    # ��������
                    f.write(f"{val_str:<15}\t{acc:.4f}\t{correct}\t{total}\n")
                    f.flush()
                else:
                    print("-> No images found.")

        print("\n" + "=" * 30)
        print(f"Batch Evaluation Complete.")
        print(f"Summary saved to: {os.path.abspath(output_file)}")


# ================= ������������ (Main) =================
if __name__ == '__main__':
    # 1. ��������
    MODEL_PATH = './models/best_model_stage0.pth'

    # ���������������������� (�� data_organizer.py ����������)
    BASE_TEST_DIR = '../AutoEvalDataGen/HXQ_SPLIT/test_acc/test_0_to_0.700_85_test1'

    # ������������
    RESULT_FILE = 'results_gen/accuracy_summary_HXQ_SPLIT_Range_test_0_to_0.700_85_test1.txt'

    # 2. ������������
    evaluator = AccuracyEvaluator(
        model_path=MODEL_PATH,
        num_classes=5,
        img_height=256,
        img_width=512,
        device='cuda'
    )

    # 3. ���� Scales
    MY_SCALES = np.arange(-1.2, 1.2001, 0.1)

    # 4. ������������
    evaluator.run_batch_evaluation(
        base_test_dir=BASE_TEST_DIR,
        output_file=RESULT_FILE,
        scales=MY_SCALES
    )
