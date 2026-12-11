%% Load Original Image
I = imread('C:\Users\cryba\MATLAB Drive\ECE_253_Project\astro_dataset\night11.jpg');
I = im2double(I);

% Crop dimensions to multiples of 16
[rows, cols, ~] = size(I);

rowsNew = floor(rows / 16) * 16;
colsNew = floor(cols / 16) * 16;

I = I(1:rowsNew, 1:colsNew, :);

fprintf('Image dimensions: %d x %d\n', ...
    size(I,1), size(I,2));

figure(1);
imshow(I);
title('Original RGB Image');

%% Convert RGB to Lab Color Space
originalLab = rgb2lab(I);

% Separate luminance and chrominance channels
L = originalLab(:,:,1);
a = originalLab(:,:,2);
b = originalLab(:,:,3);

%% Construct Single-Channel Intensity Image

photonMax = 255; % Try 100 to 500 (lower = stronger Poisson denoising)
epsilon = 2.0;   % Prevents log(0) spikes in black pixels on [0, 255] scale
intensityImage = max((L / 100) * photonMax, epsilon);

figure(2);
imshow(intensityImage, []);
title('Original Luminance Channel');

%% Multi-Resolution Aitchison Decomposition
scaling = intensityImage;

for level = 1:4

    % Horizontal orientation
    [h_l, ~] = horizontal_decomposition(scaling);
    [scaling_h, h_a] = vertical_decomposition(h_l);

    % Vertical orientation
    [v_l, ~] = vertical_decomposition(scaling);
    [scaling_v, v_a] = horizontal_decomposition(v_l);

    % Diagonal orientation
    [scaling_d, d_a] = diagonal_decomposition(scaling);

    % Save Aitchison coefficients (detail coefficients)
    horizontal_aitchison_coefficients{level} = h_a;
    vertical_aitchison_coefficients{level} = v_a;
    diagonal_aitchison_coefficients{level} = d_a;

    % Separate Noisy Observations (approximation)

    % Horizontal observations
    X_H = h_l(1:2:end-1, :);
    Y_H = h_l(2:2:end, :);

    S_H = X_H + Y_H;
    W_H = X_H - Y_H;

    % Vertical observations
    X_V = v_l(:, 1:2:end-1);
    Y_V = v_l(:, 2:2:end);

    S_V = X_V + Y_V;
    W_V = X_V - Y_V;

    % Diagonal observations
    top = scaling(1:2:end-1, :);
    bottom = scaling(2:2:end, :);

    X_D = top(:, 1:2:end-1) + bottom(:, 2:2:end);
    Y_D = top(:, 2:2:end) + bottom(:, 1:2:end);

    S_D = X_D + Y_D;
    W_D = X_D - Y_D;

    % Store Observations
    X_H_all{level} = X_H;
    Y_H_all{level} = Y_H;
    S_H_all{level} = S_H;
    W_H_all{level} = W_H;

    X_V_all{level} = X_V;
    Y_V_all{level} = Y_V;
    S_V_all{level} = S_V;
    W_V_all{level} = W_V;

    X_D_all{level} = X_D;
    Y_D_all{level} = Y_D;
    S_D_all{level} = S_D;
    W_D_all{level} = W_D;

    % Check Scaling Agreement
    fprintf('Level %d scaling differences:\n', level);
    fprintf('H-V: %.12e\n', ...
        max(abs(scaling_h(:)-scaling_v(:))));
    fprintf('H-D: %.12e\n', ...
        max(abs(scaling_h(:)-scaling_d(:))));

    % Pass common scaling to next level
    scaling = scaling_h;
    scaling_coefficients{level} = scaling;

end

%% Four-Level Three-Orientation Reconstruction (Sanity Check)

reconstructed = scaling_coefficients{4};

for level = 4:-1:1

    reconstructed = three_orientation_reconstruction( ...
        horizontal_aitchison_coefficients{level}, ...
        vertical_aitchison_coefficients{level}, ...
        diagonal_aitchison_coefficients{level}, ...
        reconstructed);

end

% Reconstruction Error

error = intensityImage - reconstructed;

fprintf('\nFour-Level Reconstruction Results\n');
fprintf('Maximum Absolute Error: %.12e\n', max(abs(error(:))));
fprintf('Mean Squared Error: %.12e\n', mean(error(:).^2));

figure(3);
subplot(1,3,1);
imagesc(intensityImage);
axis image;
colorbar;
title('Original Luminance');

subplot(1,3,2);
imagesc(reconstructed);
axis image;
colorbar;
title('Reconstructed Luminance');

subplot(1,3,3);
imagesc(abs(error));
axis image;
colorbar;
title('Absolute Error');

colormap gray;

%% Empirical Aitchison Covariance Estimation

neighborhoodSize = [3 3];

for level = 1:4

    % Horizontal orientation
    a_H = horizontal_aitchison_coefficients{level};
    A_H = im2col(a_H, neighborhoodSize, 'sliding')';
    Sigma_H{level} = cov(A_H, 1);

    % Vertical orientation
    a_V = vertical_aitchison_coefficients{level};
    A_V = im2col(a_V, neighborhoodSize, 'sliding')';
    Sigma_V{level} = cov(A_V, 1);

    % Diagonal orientation
    a_D = diagonal_aitchison_coefficients{level};
    A_D = im2col(a_D, neighborhoodSize, 'sliding')';
    Sigma_D{level} = cov(A_D, 1);

    % Display results
    fprintf('\nLevel %d:\n', level);

    fprintf('Horizontal minimum eigenvalue: %.10e\n', ...
        min(eig(Sigma_H{level})));

    fprintf('Vertical minimum eigenvalue: %.10e\n', ...
        min(eig(Sigma_V{level})));

    fprintf('Diagonal minimum eigenvalue: %.10e\n', ...
        min(eig(Sigma_D{level})));

end

%% Fast Aitchison Denoising

% Discrete prior values from Miller et al., Table I
z_parameters = {
    [0.074, 0.0074, 7.4e-6], ...
    [0.29,  0.029,  2.9e-5], ...
    [12,    1.2,    0.0012], ...
    [47,    4.7,    0.0047]
};

denoisingStrengths = [0.80 0.75 0.65 0.55];

for level = 1:4

    zValues = z_parameters{level};

    % Horizontal orientation
    horizontal_denoised{level} = fast_aitchison_denoise( ...
    horizontal_aitchison_coefficients{level}, ...
    W_H_all{level}, ...
    S_H_all{level}, ...
    Sigma_H{level}, ...
    zValues, ...
    denoisingStrengths(level));

    % Vertical orientation
    vertical_denoised{level} = fast_aitchison_denoise( ...
        vertical_aitchison_coefficients{level}, ...
        W_V_all{level}, ...
        S_V_all{level}, ...
        Sigma_V{level}, ...
        zValues, ...
        denoisingStrengths(level));

    % Diagonal orientation
    diagonal_denoised{level} = fast_aitchison_denoise( ...
        diagonal_aitchison_coefficients{level}, ...
        W_D_all{level}, ...
        S_D_all{level}, ...
        Sigma_D{level}, ...
        zValues,...
        denoisingStrengths(level));

    fprintf('Denoising completed for level %d.\n', level);

end

%% Four-Level Three-Orientation Reconstruction (Denoised)

denoised_reconstructed = scaling_coefficients{4};

for level = 4:-1:1

    denoised_reconstructed = three_orientation_reconstruction( ...
        horizontal_denoised{level}, ...
        vertical_denoised{level}, ...
        diagonal_denoised{level}, ...
        denoised_reconstructed);

end

%% Denoising Comparison

denoising_difference = intensityImage - denoised_reconstructed;

fprintf('\nDenoising Results\n');
fprintf('MSE between original and denoised luminance: %.10e\n', ...
    mean(denoising_difference(:).^2));

figure(4);

subplot(1,3,1);
imagesc(intensityImage);
axis image;
colorbar;
title('Original Luminance');

subplot(1,3,2);
imagesc(denoised_reconstructed);
axis image;
colorbar;
title('Denoised Luminance');

subplot(1,3,3);
imagesc(abs(denoising_difference));
axis image;
colorbar;
title('Absolute Difference');

colormap gray;

%% Restore Color Using Original Chrominance

denoisedL = (denoised_reconstructed / photonMax) * 100;

% Combine denoised luminance with original chrominance.
enhancedLab = cat(3, denoisedL, a, b);

% Convert back to RGB.
enhancedRGB = lab2rgb(enhancedLab);

% Keep RGB values within the valid display range.
enhancedRGB = min(max(enhancedRGB, 0), 1);

%% Display Final Color Image

figure(5);

subplot(1,2,1);
imshow(I);
title('Original RGB Image');

subplot(1,2,2);
imshow(enhancedRGB);
title('Aitchison Denoised RGB Image');

%% Display Grayscale Comparison

figure(6);

subplot(1,2,1);
imshow(intensityImage, []);
title('Original Luminance');

subplot(1,2,2);
imshow(denoised_reconstructed, []);
title('Denoised Luminance');

%% Save Denoised Image

imwrite(enhancedRGB, 'night10_denoised.png');
imwrite(I, 'night10_original.png');

fprintf('Denoised image saved as night10_denoised.png\n');