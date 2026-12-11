%% 1. Load Original Image

I = imread('C:\Users\cryba\MATLAB Drive\ECE_253_Project\astro_dataset\night11.jpg');
I = im2double(I);

% Ensure three color channels
if size(I,3) == 1
    I = repmat(I, [1 1 3]);
end

[rows, cols, ~] = size(I);

fprintf('Image dimensions: %d x %d\n', rows, cols);

% Original green channel is used as the joint-bilateral guide
G = I(:,:,2);

figure(1);
imshow(I);
title('Original RGB Image');


%% 2. Invert Input Image

I_inverted = 1 - I;

figure(2);
imshow(I_inverted);
title('Inverted RGB Image');


%% 3. Calculate Inverted Luminance

R_inv = I_inverted(:,:,1);
G_inv = I_inverted(:,:,2);
B_inv = I_inverted(:,:,3);

Y_lum = 0.299*R_inv + 0.587*G_inv + 0.114*B_inv;

figure(3);
imshow(Y_lum, []);
colorbar;
title('Inverted Image Luminance');



%% 4. Calculate Raw and Filtered Dark Channels

patchSize = 15;

% Raw dark channel: minimum across the inverted RGB channels
darkChannelRaw = min(I_inverted, [], 3);

% Filtered dark channel: retain the spatial minimum operation
% used in Zhang et al.
darkChannelFiltered = ordfilt2(darkChannelRaw, 1, ...
    true(patchSize, patchSize));


%% 5. Inspect Filtered Dark Channel

figure(5);

imshow(darkChannelFiltered, []);
colorbar;

title('Filtered Dark Channel');


%% 6. Create Enhancement Weight Map from Raw Dark Channel

% Use the raw dark channel to avoid spreading the enhancement
% weights over a large neighborhood.

darkChannelNormalized = mat2gray(darkChannelRaw);

% Low dark-channel values produce high enhancement weights.
enhancementWeight = 1 - darkChannelNormalized;

% Concentrate enhancement in darker regions.
weightGamma = 2;

enhancementWeight = enhancementWeight.^weightGamma;

% Slightly smooth the weight map to avoid abrupt transitions.
enhancementWeight = imgaussfilt(enhancementWeight, 1);

figure(6);

imshow(enhancementWeight, []);
colorbar;

title('Dark-Channel-Based Enhancement Weight');

%% 7. Estimate the Star Signal Above the Local Background

grayImage = rgb2gray(I);

% Morphological opening estimates the slowly varying background.
backgroundRadius = 10;

se = strel('disk', backgroundRadius, 0);

localBackground = imopen(grayImage, se);

% Positive image signal above the estimated local background
starResponse = max(grayImage - localBackground, 0);


figure(7);

subplot(1,3,1);
imshow(grayImage, []);
title('Original Grayscale');

subplot(1,3,2);
imshow(localBackground, []);
title('Estimated Local Background');

subplot(1,3,3);
imshow(starResponse, []);
title('Signal Above Background');


%% 8. Selectively Enhance Dark-Channel Features

% Enhancement parameters
alpha = 0.5;
gamma = 0.5;

% Use the 95th percentile of positive image responses as the
% normalization reference.

positiveResponses = starResponse(starResponse > 0);

if isempty(positiveResponses)
    starReference = 1;
else
    starReference = prctile(positiveResponses, 95);
end

% Apply enhancement using the dark-channel weight map.

enhancedResponse = starResponse + ...
    alpha .* ...
    (starResponse ./ max(starReference, 1e-6)).^gamma .* ...
    enhancementWeight;

% Reconstruct enhanced grayscale image
enhancedGray = localBackground + enhancedResponse;

enhancedGray = min(max(enhancedGray, 0), 1);


% Convert grayscale enhancement into a multiplicative RGB gain
gain = enhancedGray ./ max(grayImage, 1e-6);

E_selective = zeros(size(I));

for channel = 1:3
    E_selective(:,:,channel) = I(:,:,channel) .* gain;
end

E_selective = min(max(E_selective, 0), 1);

%% 9. Joint Bilateral Filtering

% Fixed parameters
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


        % Range weight using original green channel as guide
        guideDifference = ...
            G(targetRows,targetCols) - ...
            G(sourceRows,sourceCols);

        rangeWeight = exp( ...
            -(guideDifference.^2) / (2*sigma_r^2));


        % Combined spatial and range weights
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


% Normalize accumulated values
for channel = 1:3

    E_filtered(:,:,channel) = ...
        E_filtered(:,:,channel) ./ max(weightSum, eps);

end

E_filtered = min(max(E_filtered, 0), 1);


%% 11. Compare Results

figure(8);

subplot(1,3,1);
imshow(I);
title('Original Image');

subplot(1,3,2);
imshow(E_selective);
title('Before Bilateral Filtering');

subplot(1,3,3);
imshow(E_filtered);
title('Enhanced Image');

%% Save Denoised Image

imwrite(E_filtered, 'night10_filtered.png');

fprintf('Denoised image saved as night10_filtered.png\n');
