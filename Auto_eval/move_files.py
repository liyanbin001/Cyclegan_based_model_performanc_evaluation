import os
import shutil

# ================= �������� =================
# 1. �������� txt ��������������
RESULT_TXT_PATH = r"./results/prediction_results_HXQ_ALL.txt"  # ������������ txt ��������

# 2. ��������������������������
# ���������������������� 'normal', 'defect' ����������������
OUTPUT_ROOT_DIR = r"./Predicted_Results"

# 3. ��������: 'move' (����������������) �� 'copy' (����������������)
# �������� 'copy' ���������������������� 'move'
ACTION_MODE = 'move'


# ===========================================

def organize_images():
    # ������������������
    if not os.path.exists(OUTPUT_ROOT_DIR):
        os.makedirs(OUTPUT_ROOT_DIR)
        print(f"��������������: {OUTPUT_ROOT_DIR}")

    # ����������
    success_count = 0
    fail_count = 0

    try:
        with open(RESULT_TXT_PATH, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # ���������� (Header �� ������)
        # �������������������������� -----
        data_lines = lines[2:]

        print(f"������ {len(data_lines)} ����������������...")

        for line in data_lines:
            line = line.strip()
            if not line:
                continue

            # ���� split() ������������
            # ����������: Path | True | Predicted | Conf | Error
            parts = line.split()

            # ��������������������������������������
            if len(parts) < 3:
                print(f"[����] ��������������: {line}")
                continue

            # ������������
            # parts[0] �� Image Path
            # parts[2] �� Predicted Class (������������������Predicted ����3��)
            src_path = parts[0]
            predicted_class = parts[2]

            # �������������������������������� (�� //test/)
            src_path = os.path.normpath(src_path)

            # ������������������
            if not os.path.exists(src_path):
                print(f"[����] ������������: {src_path}")
                fail_count += 1
                continue

            # ������������������
            dest_dir = os.path.join(OUTPUT_ROOT_DIR, predicted_class)
            if not os.path.exists(dest_dir):
                os.makedirs(dest_dir)

            # ��������������������
            file_name = os.path.basename(src_path)
            dest_path = os.path.join(dest_dir, file_name)

            try:
                if ACTION_MODE == 'move':
                    shutil.move(src_path, dest_path)
                else:
                    shutil.copy2(src_path, dest_path)

                success_count += 1
                # ������������������������������������������
                # print(f"[{predicted_class}] {file_name}")

            except Exception as e:
                print(f"[����] �������� {src_path}: {e}")
                fail_count += 1

    except FileNotFoundError:
        print(f"����: �������������� {RESULT_TXT_PATH}")
    except Exception as e:
        print(f"������������: {e}")

    print("-" * 30)
    print("�������� Summary:")
    print(f"����: {success_count}")
    print(f"����: {fail_count}")
    print(f"������������: {OUTPUT_ROOT_DIR}")


if __name__ == "__main__":
    organize_images()
