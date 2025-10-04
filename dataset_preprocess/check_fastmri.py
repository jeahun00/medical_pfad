import h5py
import argparse # argparse 모듈을 임포트합니다.

def print_h5_structure(filepath):
    """
    주어진 경로의 H5 파일을 열고 내부 구조를 출력합니다.

    Args:
        filepath (str): 검사할 H5 파일의 경로
    """
    try:
        # 파일을 읽기 모드('r')로 엽니다.
        with h5py.File(filepath, 'r') as hf:
            print(f"--- '{filepath}' 파일 구조 ---")
            
            # visititems 메서드를 사용하여 파일 내 모든 항목을 순회합니다.
            def print_item(name, obj):
                # 깊이에 따라 들여쓰기를 조절합니다.
                depth = name.count('/')
                indent = '  ' * depth

                # 객체가 데이터셋(실제 데이터)인 경우
                if isinstance(obj, h5py.Dataset):
                    print(f"{indent} L [Dataset] {obj.name} | Shape: {obj.shape} | Dtype: {obj.dtype}")
                # 객체가 그룹(폴더)인 경우
                elif isinstance(obj, h5py.Group):
                    print(f"{indent} L [Group] {obj.name}")

            # 정의한 함수를 모든 항목에 적용합니다.
            hf.visititems(print_item)
            print("------------------------------------")

    except FileNotFoundError:
        print(f"오류: '{filepath}' 파일을 찾을 수 없습니다.")
    except OSError:
        print(f"오류: '{filepath}' 파일을 열 수 없습니다. 유효한 H5 파일이 아니거나 손상되었을 수 있습니다.")
    except Exception as e:
        print(f"알 수 없는 오류가 발생했습니다: {e}")

# 이 스크립트가 직접 실행될 때만 아래 코드가 동작합니다.
if __name__ == "__main__":
    # 1. ArgumentParser 객체를 생성합니다.
    parser = argparse.ArgumentParser(description="HDF5 파일의 내부 구조를 출력하는 스크립트")

    # 2. 'filepath'라는 이름의 인자를 추가합니다. 이 인자는 필수입니다.
    parser.add_argument("filepath", type=str, help="구조를 확인할 H5 파일의 전체 경로")

    # 3. 커맨드 라인에서 주어진 인자들을 파싱합니다.
    args = parser.parse_args()

    # 4. 파싱된 인자(args.filepath)를 함수에 전달하여 실행합니다.
    print_h5_structure(args.filepath)
    
    
"""
python dataset_preprocess/check_fastmri.py /code/code/datasets/FastMRI/Knee/multicoil_test/file1000082.h5

"""