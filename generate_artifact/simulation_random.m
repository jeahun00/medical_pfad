clear; clc;

% data path of motion-free data
path_free = '/';
% data path for saving motion-corrupted data
path_corrupted = '/';

if ~exist(path_corrupted, 'dir')
    mkdir(path_corrupted);
end

% list of subjects
list_sub = dir(path_free);
len_sub = length(list_sub);

for i = 3:len_sub
    path_free_sub = [path_free, list_sub(i).name, '/'];
    path_corrupted_sub = [path_corrupted, list_sub(i).name, '/'];
    
    if ~exist(path_corrupted_sub, 'dir')
        mkdir(path_corrupted_sub);
    end
    
    % list of slices(images)
    list_slice = dir(path_free_sub);
    num_slice = length(list_slice);
    
    for j = 3:num_slice
        % file with motion-free image
        file = load([path_free_sub, list_slice(j).name]);
        % motion-free image
        free_img = file.img;
        [nY, nX] = size(free_img);
        % k-space of motion-free image
        free_k = fftshift(fft2(free_img));
        % k-space of motion-corrupted image
        corrupted_k = zeros([nY, nX]);
        
        for n = 1:nY
            p_tx = rand('single');
            p_ty = rand('single');
            p_r = rand('single');
            
            delta_x = 0;
            delta_y = 0;
            ang = 0;
            
            if p_tx > 0.75
                % shift along x-axis
                delta_x = rand('single') * 28 - 14;
            end
            if p_ty > 0.75
                % shift along y-axis
                delta_y = rand('single') * 14 - 7;
            end
            if p_r > 0.75
                % rotation
                ang = rand('single') * 4 - 2;
            end

            % shifted/rotated image
            tmp_img = imtranslate(imrotate(free_img, ang, 'crop', 'bilinear'), [delta_x, delta_y]);
            tmp_k = fftshift(fft2(tmp_img));
            % fill the k-space of motion-corrupted image
            corrupted_k(n, :) = tmp_k(n, :);
        end
        
        % motion-free region due to motion delay time
        lines = round(0.1 * nY);
        s = round((nY - lines) / 2) + 1;
        e = s + lines - 1;
        corrupted_k(s:e, :) = free_k(s:e, :);  
        
        % motion-corrupted image
        img = real(ifft2(ifftshift(corrupted_k)));
        val = max(img(:));
        
        % normalize image
        img = img / val;
        save([path_corrupted_sub, list_slice(j).name], 'img', 'val');
    end
end