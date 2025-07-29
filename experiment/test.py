import re
import openpyxl
from openpyxl.utils.exceptions import InvalidFileException
import sys
import os

def process_log_file(log_filename, computer_name):
    excel_filepath = "result.xlsx"
    log_dir = "./log"
    log_filepath = os.path.join(log_dir, log_filename)

    if not os.path.exists(log_filepath):
        print(f"로그 파일 '{log_filepath}'이(가) 존재하지 않습니다.")
        return

    try:
        # 파일 존재 여부 확인 및 예외 처리 추가
        if not os.path.exists(excel_filepath):
            workbook = openpyxl.Workbook()
            sheet = workbook.active
            sheet.append(["Computer", "Logfile", "Epoch", "mAP", "mAP_50", "lr", "loss_rpn_cls", "loss_rpn_bbox", "loss_cls", "acc", "loss_bbox", "eta", "time", "data_time", "memory"])
        else:
            workbook = openpyxl.load_workbook(excel_filepath)
            sheet = workbook.active

    except InvalidFileException:
        print(f"엑셀 파일 '{excel_filepath}'이(가) 손상되었습니다. 새 파일을 생성합니다.")
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.append(["Computer", "Logfile", "Epoch", "mAP", "mAP_50", "lr", "loss_rpn_cls", "loss_rpn_bbox", "loss_cls", "acc", "loss_bbox", "eta", "time", "data_time", "memory"])
    except Exception as e:
        print(f"엑셀 파일 처리 중 예외 발생: {e}")
        return

    try:
        with open(log_filepath, 'r') as f:
            log_data = f.read()

        # 정규 표현식을 사용하여 로그에서 필요한 정보 추출 (수정 필요!)
        val_data = re.findall(r"Epoch\(val\) \[(\d+)\]\[\d+/7009\]\s+coco/bbox_mAP:\s*(\d+\.?\d*)\s+coco/bbox_mAP_50:\s*(\d+\.?\d*)", log_data)

        best_epoch = None
        best_map = -1.0
        best_map50 = -1.0
        best_epoch_data = []

        for epoch, mAP, mAP50 in val_data:
            try:
                mAP = float(mAP)
                mAP50 = float(mAP50)
                if mAP > best_map:
                    best_map = mAP
                    best_map50 = mAP50
                    best_epoch = int(epoch)
                    # 추가 정보 추출 (정규표현식 수정 필요)
                    epoch_data_match = re.search(rf"Epoch\(train\) \[{best_epoch}\]\[\d+/7009\] lr:\s*(\d+\.?\d*e-\d+)\s.+ loss_rpn_cls:\s*(\d+\.?\d*)\s+loss_rpn_bbox:\s*(\d+\.?\d*)\s+loss_cls:\s*(\d+\.?\d*)\s+acc:\s*(\d+\.?\d*)\s+loss_bbox:\s*(\d+\.?\d+)", log_data)
                    if epoch_data_match:
                        best_epoch_data = [computer_name, log_filename, best_epoch, mAP, mAP50] + [g for g in epoch_data_match.groups()]
                    else:
                        best_epoch_data = [computer_name, log_filename, best_epoch, mAP, mAP50] + [''] * 9

            except ValueError as e:
                print(f"로그 파일 '{log_filepath}'의 에포크 {epoch}에서 mAP 또는 mAP50 값이 유효하지 않습니다. 오류: {e}, 무시합니다.")
                continue
            except Exception as e:
                print(f"로그 파일 '{log_filepath}' 처리 중 예외 발생: {e}")
                return

        if best_epoch is not None:
            sheet.append(best_epoch_data)
            workbook.save(excel_filepath)
            print(f"엑셀 파일 '{excel_filepath}'에 로그 파일 '{log_filename}'의 최고 mAP 및 mAP50 에포크 정보가 성공적으로 추가되었습니다.")
        else:
            print(f"로그 파일 '{log_filename}'에서 유효한 mAP 또는 mAP50 데이터를 찾을 수 없습니다.")

    except Exception as e:
        print(f"로그 파일 읽기 또는 처리 중 오류 발생: {e}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("사용법: python your_script_name.py <computer_name> <log_filename>")
        sys.exit(1)

    computer_name = sys.argv[1]
    log_filename = sys.argv[2]

    process_log_file(log_filename, computer_name)
