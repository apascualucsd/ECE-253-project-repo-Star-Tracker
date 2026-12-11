
%% AITCHISON DENOISING EVALUATION
% Five original astronomical images
% No artificial noise added
% Evaluation using MSE, PSNR, SSIM, and star-to-background contrast
% Final results averaged across all five images

clear;
clc;
close all;


%% 1. Experimental Settings

imageNames = {
    'C:\Users\cryba\MATLAB Drive\ECE_253_Project\astro_dataset\night11.jpg'
    'C:\Users\cryba\MATLAB Drive\ECE_253_Project\astro_dataset\night12.jpg'
    'C:\Users\cryba\MATLAB Drive\ECE_253_Project\astro_dataset\night13.jpg'
    'C:\Users\cryba\MATLAB Drive\ECE_253_Project\astro_dataset\night14.jpg'
    'C:\Users\cryba\MATLAB Drive\ECE_253_Project\astro_dataset\night15.jpg'
};

% Aitchison parameters
photonMax = 255;
epsilon = 2.0;

% Output folder
outputFolder = 'Aitchison_PNG_Results3';

if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end


%% 2. Initialize Results

numImages = length(imageNames);

% Columns:
% 1 = Denoised MSE
% 2 = Denoised PSNR
% 3 = Denoised SSIM
% 4 = Original Star Contrast
% 5 = Denoised Star Contrast

allResults = zeros(numImages, 5);


%% 3. Process All Five Original Images

for imageIndex = 1:numImages

    fprintf('\nProcessing %s...\n', imageNames{imageIndex});

    %% Load Original Image

    I_original = im2double(imread(imageNames{imageIndex}));

    % Ensure three color channels
    if size(I_original,3) == 1
        I_original = repmat(I_original, [1 1 3]);
    elseif size(I_original,3) == 4
        I_original = I_original(:,:,1:3);
    end

    % Crop dimensions to multiples of 16
    [rows, cols, ~] = size(I_original);

    rowsNew = floor(rows / 16) * 16;
    colsNew = floor(cols / 16) * 16;

    I_original = I_original(1:rowsNew, 1:colsNew, :);


    %% Create Original Luminance Reference

    originalLab = rgb2lab(I_original);

    originalL = originalLab(:,:,1);

    referenceIntensity = max( ...
        (originalL / 100) * photonMax, epsilon);

    referenceNormalized = referenceIntensity / photonMax;


    %% Select Star and Background Regions

    figure;
    imshow(referenceNormalized, []);

    title({'Select the center of an isolated star', ...
           'Click once, then press Enter'});

    [xStar, yStar] = ginput(1);

    close;

    % Create coordinate grids
    [colsGrid, rowsGrid] = meshgrid( ...
        1:size(referenceNormalized,2), ...
        1:size(referenceNormalized,1));

    distance = sqrt( ...
        (colsGrid-xStar).^2 + (rowsGrid-yStar).^2);

    % Star region: radius of 3 pixels
    starMask = distance <= 3;

    % Background region: ring between 6 and 10 pixels
    backgroundMask = distance >= 6 & distance <= 10;


    %% Apply Aitchison Denoising to Original Image

    [denoisedIntensity, enhancedRGB] = ...
        aitchisonDenoise( ...
            I_original, photonMax, epsilon);


    %% Normalize Denoised Luminance

    denoisedNormalized = denoisedIntensity / photonMax;

    denoisedNormalized = ...
        min(max(denoisedNormalized, 0), 1);


    %% Save Original and Denoised Images

    [~, baseName, ~] = fileparts(imageNames{imageIndex});

    % Original RGB
    imwrite(I_original, ...
        fullfile(outputFolder, [baseName '_original.png']));

    % Denoised RGB
    imwrite(enhancedRGB, ...
        fullfile(outputFolder, [baseName '_denoised.png']));

    % Original luminance
    imwrite(referenceNormalized, ...
        fullfile(outputFolder, [baseName '_original_luminance.png']));

    % Denoised luminance
    imwrite(denoisedNormalized, ...
        fullfile(outputFolder, [baseName '_denoised_luminance.png']));


    %% Calculate Evaluation Metrics

    % MSE: difference between denoised and original RGB images
    mseDenoised = immse(enhancedRGB, I_original);

    % PSNR
    psnrDenoised = 10 * log10( ...
        1 / max(mseDenoised, eps));

    % SSIM: compare denoised and original luminance
    ssimDenoised = ssim( ...
        denoisedNormalized, referenceNormalized);


    %% Calculate Star-to-Background Contrast

    contrastOriginal = ...
        mean(referenceNormalized(starMask)) - ...
        mean(referenceNormalized(backgroundMask));

    contrastDenoised = ...
        mean(denoisedNormalized(starMask)) - ...
        mean(denoisedNormalized(backgroundMask));


    %% Store Results

    allResults(imageIndex,:) = [
        mseDenoised, ...
        psnrDenoised, ...
        ssimDenoised, ...
        contrastOriginal, ...
        contrastDenoised
    ];


    %% Display Original and Denoised Images

    figure;

    subplot(1,3,1);
    imshow(I_original);
    title('Original RGB Image');

    subplot(1,3,2);
    imshow(enhancedRGB);
    title('Aitchison Denoised RGB Image');

    subplot(1,3,3);
    imshowpair(referenceNormalized, ...
        denoisedNormalized, 'montage');
    title('Original vs Denoised Luminance');


    fprintf('Completed %s\n', imageNames{imageIndex});

end


%% 4. Calculate Average Across All Five Images

overallAverage = mean(allResults, 1);


%% 5. Create Results Table

Results = table( ...
    imageNames, ...
    allResults(:,1), ...
    allResults(:,2), ...
    allResults(:,3), ...
    allResults(:,4), ...
    allResults(:,5), ...
    'VariableNames', {
        'Image', ...
        'Denoised_MSE', ...
        'Denoised_PSNR', ...
        'Denoised_SSIM', ...
        'Original_Star_Contrast', ...
        'Denoised_Star_Contrast'
    });


% Add overall average as the final row
AverageRow = table( ...
    {'AVERAGE'}, ...
    overallAverage(1), ...
    overallAverage(2), ...
    overallAverage(3), ...
    overallAverage(4), ...
    overallAverage(5), ...
    'VariableNames', Results.Properties.VariableNames);

Results = [Results; AverageRow];


%% 6. Display Results

disp(' ');
disp('AITCHISON DENOISING: EVALUATION RESULTS');
disp(Results);


fprintf('\nAVERAGE RESULTS ACROSS FIVE IMAGES\n');

fprintf('\nMSE:\n');
fprintf('Denoised: %.6f\n', overallAverage(1));

fprintf('\nPSNR:\n');
fprintf('Denoised: %.4f dB\n', overallAverage(2));

fprintf('\nSSIM:\n');
fprintf('Denoised: %.6f\n', overallAverage(3));

fprintf('\nSTAR-TO-BACKGROUND CONTRAST:\n');
fprintf('Original: %.6f\n', overallAverage(4));
fprintf('Denoised: %.6f\n', overallAverage(5));


%% 7. Save Results

writetable(Results, ...
    'Aitchison_Denoising_Original_Results.csv');

fprintf('\nResults saved to Aitchison_Denoising_Original_Results.csv\n');

fprintf('PNG images saved in %s\n', outputFolder);


%% ============================================================
% FUNCTION: AITCHISON DENOISING
% ============================================================

function [denoisedIntensity, enhancedRGB] = ...
    aitchisonDenoise(I, photonMax, epsilon)

    %% 1. Crop Image to Multiples of 16

    I = im2double(I);

    [rows, cols, ~] = size(I);

    rowsNew = floor(rows / 16) * 16;
    colsNew = floor(cols / 16) * 16;

    I = I(1:rowsNew, 1:colsNew, :);


    %% 2. Convert RGB to Lab Color Space

    originalLab = rgb2lab(I);

    L = originalLab(:,:,1);
    a = originalLab(:,:,2);
    b = originalLab(:,:,3);


    %% 3. Construct Single-Channel Intensity Image

    intensityImage = max( ...
        (L / 100) * photonMax, epsilon);


    %% 4. Multi-Resolution Aitchison Decomposition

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


        % Store Aitchison coefficients
        horizontal_aitchison_coefficients{level} = h_a;
        vertical_aitchison_coefficients{level} = v_a;
        diagonal_aitchison_coefficients{level} = d_a;


        %% Separate Observations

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


        %% Store Observations

        W_H_all{level} = W_H;
        S_H_all{level} = S_H;

        W_V_all{level} = W_V;
        S_V_all{level} = S_V;

        W_D_all{level} = W_D;
        S_D_all{level} = S_D;


        %% Pass Common Scaling to Next Level

        scaling = scaling_h;

        scaling_coefficients{level} = scaling;

    end


    %% 5. Empirical Aitchison Covariance Estimation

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

    end


    %% 6. Fast Aitchison Denoising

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
            zValues, ...
            denoisingStrengths(level));

    end


    %% 7. Four-Level Three-Orientation Reconstruction

    denoised_reconstructed = scaling_coefficients{4};

    for level = 4:-1:1

        denoised_reconstructed = three_orientation_reconstruction( ...
            horizontal_denoised{level}, ...
            vertical_denoised{level}, ...
            diagonal_denoised{level}, ...
            denoised_reconstructed);

    end


    %% 8. Restore Color Using Original Chrominance

    denoisedIntensity = min( ...
        max(denoised_reconstructed, 0), photonMax);

    denoisedL = ...
        (denoisedIntensity / photonMax) * 100;

    enhancedLab = cat(3, denoisedL, a, b);

    enhancedRGB = lab2rgb(enhancedLab);

    enhancedRGB = min(max(enhancedRGB, 0), 1);

end
