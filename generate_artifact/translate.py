import SimpleITK as sitk
import glob
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import rotate
from scipy.fft import fft2, fftshift, ifft2, ifftshift
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def random_translate_image(image, translation_range):
    """
    在水平或垂直方向上进行随机平移

    参数：
    - image: 输入图像（NumPy 数组）
    - translation_range: 平移范围，例如 (1, 10) 表示从1到10的平移
    - direction: 平移方向，'horizontal' 表示水平方向，'vertical' 表示垂直方向

    返回：
    - 平移后的图像（NumPy 数组）
    """
    direction = np.random.choice([0, 1, 2, 3])
    translated_images = np.zeros(image.shape)
    for i in range(10):
        num_steps = np.random.randint(translation_range[0], translation_range[1] + 1)
        if direction == 0:
            translated_image = np.roll(image, num_steps, axis=0)
        elif direction == 1:
            translated_image = np.roll(image, num_steps, axis=1)
        elif direction == 2:
            translated_image = np.roll(image, -num_steps, axis=0)
        elif direction == 3:
            translated_image = np.roll(image, -num_steps, axis=1)
        else:
            raise ValueError("Invalid direction. Use 'horizontal' or 'vertical'.")
        translated_images += translated_image
    return translated_images / 10


path = '/data/XJH/data/brain/test_nii/*nii.gz'  # nii.gz path
out_path = '/data/XJH/data/brain/test_npy'
ori_path = os.path.join(out_path, 'src')  # source save path
translate_path = os.path.join(out_path, 'translate')  # motion-corrupted save path
os.makedirs(ori_path, exist_ok=True)
os.makedirs(translate_path, exist_ok=True)
path_list = glob.glob(path)
path_list.sort()

p_n = 0
s_n = 0
n = 0
size = 256
slices = list(range(160, 170)) + list(range(190, 200))
for p in path_list:
    name = p.split('/')[-1].split('.')[0]
    print(f'resample {name}')
    ori_data = sitk.GetArrayFromImage(sitk.ReadImage(p))
    for c in slices:
        if ori_data[c].max() == 0 and ori_data[c].min() == 0:
            continue
        image = ori_data[c]
        shape = image.shape[0]
        img_c = image[(shape - size) // 2:(shape + size) // 2, :]

        img_crop = (img_c - img_c.min()) / (img_c.max() - img_c.min())

        one = np.abs(np.fft.fftfreq(img_crop.shape[0], d=1 / np.pi)) < np.pi / 10
        zero = np.abs(np.fft.fftfreq(img_crop.shape[0], d=1 / np.pi)) > np.pi / 10
        ky = np.expand_dims(np.abs(np.fft.fftfreq(img_crop.shape[0], d=1 / np.pi)), axis=1)

        k_space_0 = fft2(img_crop)
        low_freq = np.zeros_like(img_crop, dtype=np.complex64)
        h_f = np.zeros_like(img_crop, dtype=np.complex64)
        low_freq[one, :] = k_space_0[one, :]
        h_f[zero, :] = k_space_0[zero, :]

        rotation_angle = np.random.uniform(-2, 2)  # 旋转角度在 [-2°, 2°] 之间
        rotated_image = rotate(img_crop, rotation_angle, reshape=False)

        high_freq = np.zeros_like(rotated_image, dtype=np.complex64)
        k_space_1 = fft2(rotated_image)
        dert = np.expand_dims(np.random.uniform(-37, 37, size=k_space_1.shape[1]), axis=0).T

        k_space_1 *= np.exp(-1j * dert * ky)
        high_freq[zero, :] = k_space_1[zero, :]

        k_space_all = low_freq + high_freq
        modified_image = np.abs(ifft2(k_space_all))
        modified_image = modified_image.clip(0, 1)

        psnr_value = peak_signal_noise_ratio(modified_image, img_crop, data_range=img_crop.max() - img_crop.min())
        ssim_value = structural_similarity(modified_image, img_crop, data_range=img_crop.max() - img_crop.min())
        p_n += psnr_value
        s_n += ssim_value
        n += 1
        print(f'PSNR: {psnr_value:.2f}')
        print(f'SSIM: {ssim_value:.4f}')
        plt.imshow(modified_image, cmap='gray')
        plt.show()  # show the motion-corrupted image

        # np.save(f'{ori_path}/{name}_{c}.npy', img_crop)
        # np.save(f'{translate_path}/{name}_{c}.npy', modified_image)

print(f'avg PSNR: {p_n / n:.2f}')
print(f'avg SSIM: {s_n / n:.4f}')
