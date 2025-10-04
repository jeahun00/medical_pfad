clear; clc;

% data path of motion-free data
path_free = '';
% data path for saving motion-corrupted data
path_corrupted = '';

if ~exist(path_corrupted, 'dir')
    mkdir(path_corrupted);
end

% list of subjects
list_sub = dir(path_free);
num_sub = length(list_sub);

for i = 3:num_sub
    path_free_sub = [path_free, list_sub(i).name];
    path_corrupted_sub = [path_corrupted, list_sub(i).name];
    
    if ~exist(path_corrupted_sub, 'dir')
        mkdir(path_corrupted_sub);
    end
    
    % list of slices(images)
    list_slice = dir(path_free_sub);
    num_slice = length(list_slice);
    
    for j = 3:num_slice
        % motion-free image
        free_img = single(dicomread([path_free_sub, list_slice(j).name]));
        % k-space of motion-free image
        free_k = fftshift(fft2(free_img));
        [nY, nX] = size(free_img);
        
        alpha = single(rand() * 4.9 + 0.1); % period of sinusoidal function
        k_y = single(-nY / 2 + 1:nY / 2);
        beta = single(rand()) * pi / 4; % phase shift of sinusoidal function
        delta = single(rand() * 20 + 10); % number of pixel (displacement)
        
        phi = (2 * pi * k_y * delta .* sin(alpha * 2 * pi * k_y / nY + beta) / nY)'; % make phase error

        mask = ones(nY, nX);
        lines = round((rand() * 0.1 + 0.1) * nY);
        s = round((nY - lines) / 2) + 1;
        e = s + lines - 1;
        mask(s:e, :) = 0; % set errors in ACS region to zero
        
        phi = phi .* mask;
        error = exp(-1j * phi);
        
        % multiply phase error to motion-free k-space
        corrupted_k = free_k .* error;
        % motion-corrupted image
        img = real(ifft2(ifftshift(corrupted_k)));
        val = max(img(:));
        
        % normalize image
        img = img / val;
        save([path_corrupted_sub, extractBefore(list_slice(j).name, 'dcm'), 'mat'], 'img', 'val');
    end
end