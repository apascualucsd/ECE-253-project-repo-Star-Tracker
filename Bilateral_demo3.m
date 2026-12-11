
%% EVALUATION OF MODIFIED ZHANG METHOD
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


%% Create Output Folder

outputFolder = 'Zhang_PNG_Results3';

if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end


%% 2. Initialize Results

numImages = length(imageNames);

% Columns:
% 1 = Processed MSE
% 2 = Processed PSNR
% 3 = Processed SSIM
% 4 = Original Star Contrast
% 5 = Processed Star Contrast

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


    %% Convert Original Image to Grayscale

    grayOriginal = rgb2gray(I_original);


    %% Select Star and Background Regions

    figure;

    imshow(grayOriginal, []);

    title({'Select the center of an isolated star', ...
           'Click once, then press Enter'});

    [xStar, yStar] = ginput(1);

    close;


    % Create coordinate grids
    [cols, rows] = meshgrid( ...
        1:size(grayOriginal,2), ...
        1:size(grayOriginal,1));

    distance = sqrt((cols-xStar).^2 + (rows-yStar).^2);


    % Star region: radius of 3 pixels
    starMask = distance <= 3;

    % Background region: ring between 6 and 10 pixels
    backgroundMask = distance >= 6 & distance <= 10;


    %% Apply Modified Zhang Method to Original Image

    I_processed = modifiedZhang(I_original);


    %% Convert Processed Image to Grayscale

    grayProcessed = rgb2gray(I_processed);


    %% Save Original and Processed Images

    [~, baseName, ~] = fileparts(imageNames{imageIndex});


    % Save RGB images
    imwrite(I_original, fullfile(outputFolder, ...
        [baseName '_original.png']));

    imwrite(I_processed, fullfile(outputFolder, ...
        [baseName '_enhanced.png']));


    % Save grayscale images
    imwrite(grayOriginal, fullfile(outputFolder, ...
        [baseName '_original_grayscale.png']));

    imwrite(grayProcessed, fullfile(outputFolder, ...
        [baseName '_enhanced_grayscale.png']));


    %% Calculate Evaluation Metrics

    % MSE: difference between processed and original RGB images
    mseProcessed = immse(I_processed, I_original);


    % PSNR
    psnrProcessed = 10 * log10( ...
        1 / max(mseProcessed, eps));


    % SSIM using grayscale images
    ssimProcessed = ssim(grayProcessed, grayOriginal);


    %% Calculate Star-to-Background Contrast

    % Original image contrast
    contrastOriginal = ...
        mean(grayOriginal(starMask)) - ...
        mean(grayOriginal(backgroundMask));


    % Processed image contrast
    contrastProcessed = ...
        mean(grayProcessed(starMask)) - ...
        mean(grayProcessed(backgroundMask));


    %% Store Results

    allResults(imageIndex,:) = [
        mseProcessed, ...
        psnrProcessed, ...
        ssimProcessed, ...
        contrastOriginal, ...
        contrastProcessed
    ];


    %% Display Original and Processed Images

    figure;

    subplot(1,3,1);
    imshow(I_original);
    title('Original Image');

    subplot(1,3,2);
    imshow(I_processed);
    title('Modified Zhang Output');

    subplot(1,3,3);
    imshowpair(grayOriginal, grayProcessed, 'montage');
    title('Original vs Processed Grayscale');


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
        'Processed_MSE', ...
        'Processed_PSNR', ...
        'Processed_SSIM', ...
        'Original_Star_Contrast', ...
        'Processed_Star_Contrast'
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
disp('MODIFIED ZHANG METHOD: EVALUATION RESULTS');
disp(Results);


fprintf('\nAVERAGE RESULTS ACROSS FIVE IMAGES\n');

fprintf('\nMSE:\n');
fprintf('Processed: %.6f\n', overallAverage(1));

fprintf('\nPSNR:\n');
fprintf('Processed: %.4f dB\n', overallAverage(2));

fprintf('\nSSIM:\n');
fprintf('Processed: %.6f\n', overallAverage(3));

fprintf('\nSTAR-TO-BACKGROUND CONTRAST:\n');
fprintf('Original:  %.6f\n', overallAverage(4));
fprintf('Processed: %.6f\n', overallAverage(5));


%% 7. Save Results

writetable(Results, 'Zhang_Method_Original_Results3.csv');

fprintf('\nResults saved to Zhang_Method_Original_Results3.csv\n');

fprintf('PNG images saved in %s\n', outputFolder);


%% ============================================================
% FUNCTION: MODIFIED ZHANG METHOD
% ============================================================

function E_filtered = modifiedZhang(I)

    I = im2double(I);

    [rows, cols, ~] = size(I);

    % Original green channel used as joint-bilateral guide
    G = I(:,:,2);


    %% 1. Invert Input Image

    I_inverted = 1 - I;


    %% 2. Calculate Inverted Luminance

    R_inv = I_inverted(:,:,1);
    G_inv = I_inverted(:,:,2);
    B_inv = I_inverted(:,:,3);

    Y_lum = 0.299*R_inv + ...
            0.587*G_inv + ...
            0.114*B_inv;


    %% 3. Calculate Raw and Filtered Dark Channels

    patchSize = 15;

    darkChannelRaw = min(I_inverted, [], 3);

    darkChannelFiltered = ordfilt2( ...
        darkChannelRaw, 1, ...
        true(patchSize, patchSize));


    %% 4. Create Enhancement Weight Map

    darkChannelNormalized = mat2gray(darkChannelRaw);

    enhancementWeight = 1 - darkChannelNormalized;

    weightGamma = 2;

    enhancementWeight = enhancementWeight.^weightGamma;

    enhancementWeight = imgaussfilt(enhancementWeight, 1);


    %% 5. Estimate Local Background and Star Signal

    grayImage = rgb2gray(I);

    backgroundRadius = 10;

    se = strel('disk', backgroundRadius, 0);

    localBackground = imopen(grayImage, se);

    starResponse = max(grayImage - localBackground, 0);


    %% 6. Selective Enhancement

    alpha = 0.5;
    gamma = 0.5;

    positiveResponses = starResponse(starResponse > 0);

    if isempty(positiveResponses)
        starReference = 1;
    else
        starReference = prctile(positiveResponses, 95);
    end

    enhancedResponse = starResponse + ...
        alpha .* ...
        (starResponse ./ max(starReference, 1e-6)).^gamma .* ...
        enhancementWeight;

    enhancedGray = localBackground + enhancedResponse;

    enhancedGray = min(max(enhancedGray, 0), 1);


    %% 7. RGB Reconstruction

    gain = enhancedGray ./ max(grayImage, 1e-6);

    E_selective = zeros(size(I));

    for channel = 1:3
        E_selective(:,:,channel) = ...
            I(:,:,channel) .* gain;
    end

    E_selective = min(max(E_selective, 0), 1);


    %% 8. Joint Bilateral Filtering

    sigma_s = 8;
    sigma_r = 0.01;
    patchRadius = 5;

    E_filtered = zeros(size(E_selective));

    weightSum = zeros(rows, cols);


    for dy = -patchRadius:patchRadius

        for dx = -patchRadius:patchRadius

            % Spatial Gaussian weight
            spatialWeight = exp( ...
                -(dx^2 + dy^2) / (2*sigma_s^2));


            % Valid overlapping image regions
            rowStart = max(1, 1-dy);
            rowEnd = min(rows, rows-dy);

            colStart = max(1, 1-dx);
            colEnd = min(cols, cols-dx);

            sourceRows = rowStart+dy:rowEnd+dy;
            sourceCols = colStart+dx:colEnd+dx;

            targetRows = rowStart:rowEnd;
            targetCols = colStart:colEnd;


            % Range weight using original green channel
            guideDifference = ...
                G(targetRows,targetCols) - ...
                G(sourceRows,sourceCols);

            rangeWeight = exp( ...
                -(guideDifference.^2) / (2*sigma_r^2));


            % Combined weights
            weights = spatialWeight .* rangeWeight;


            % Accumulate weighted RGB values
            for channel = 1:3

                E_filtered(targetRows,targetCols,channel) = ...
                    E_filtered(targetRows,targetCols,channel) + ...
                    weights .* ...
                    E_selective(sourceRows,sourceCols,channel);

            end


            weightSum(targetRows,targetCols) = ...
                weightSum(targetRows,targetCols) + weights;

        end

    end


    %% 9. Normalize Filtered Image

    for channel = 1:3

        E_filtered(:,:,channel) = ...
            E_filtered(:,:,channel) ./ max(weightSum, eps);

    end

    E_filtered = min(max(E_filtered, 0), 1);

end
