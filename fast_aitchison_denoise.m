
function a_denoised = fast_aitchison_denoise(a, W, S, Sigma, zValues, denoisingStrength)
    %% Extract 3x3 Neighborhoods

    neighborhoodSize = [3 3];

    A = im2col(a, neighborhoodSize, 'sliding')';
    W_patches = im2col(W, neighborhoodSize, 'sliding')';
    S_patches = im2col(S, neighborhoodSize, 'sliding')';

    %% Eigen-Decomposition of Covariance Matrix

    % Symmetrize covariance matrix to reduce numerical asymmetry
    Sigma = (Sigma + Sigma') / 2;

    [eigenvectors, D] = eig(Sigma);

    % Sort eigenvalues in descending order
    [lambda, idx] = sort(diag(D), 'descend');
    eigenvectors = eigenvectors(:, idx);

    % Paper's convention: Sigma = Q' * Lambda * Q
    Q = eigenvectors';

    %% Transform Aitchison Coefficients and Observations

    V = Q * W_patches';

    %% Average Observation Sum for Each Neighborhood

    S_bar = mean(S_patches, 2)';

    %% Discrete Prior Parameters

    piValues = ones(1, length(zValues)) / length(zValues);

    K = length(zValues);
    N = length(lambda);

    numPatches = size(A, 1);

    %% Calculate Log Weights for Each Prior Value

    logWeights = zeros(K, numPatches);

    for k = 1:K

        z = zValues(k);

        % Exponential term in Equation (31)
        exponent = sum(V.^2 .* ...
            (4 * z * lambda) ./ ...
            (S_bar .* (z * lambda) + 4), 1) / 8;

        % Logarithm of the normalization denominator
        logNormalization = 0.5 * sum(log( ...
            2 * pi * (4 ./ (z * lambda) + S_bar)), 1);

        % Log posterior weight, including prior probability
        logWeights(k, :) = exponent ...
                         - logNormalization ...
                         + log(piValues(k));

    end

    %% Normalize Weights Numerically

    % Subtract maximum to prevent exponential overflow
    maxLogWeight = max(logWeights, [], 1);

    weights = exp(logWeights - maxLogWeight);

    weights = weights ./ sum(weights, 1);

    %% Estimate Transformed Aitchison Coefficients

    u_denoised = zeros(N, numPatches);

    for k = 1:K

        z = zValues(k);

        shrinkage = (2 * z * lambda) ./ ...
                    (S_bar .* (z * lambda) + 4);

        candidate = shrinkage .* V;

        u_denoised = u_denoised + ...
                     weights(k, :) .* candidate;

    end

    %% Transform Back to Original Aitchison Coordinates

    A_denoised = Q' * u_denoised;

   
%% Reconstruct Coefficient Map by Averaging Overlapping Patches

% Each column contains one denoised 3x3 neighborhood
patches = A_denoised;

% Dimensions of original coefficient map
[rows, cols] = size(a);

% Number of sliding neighborhoods
numPatchRows = rows - neighborhoodSize(1) + 1;
numPatchCols = cols - neighborhoodSize(2) + 1;

expectedPatches = numPatchRows * numPatchCols;

% Check patch count
if size(patches, 2) ~= expectedPatches
    error('Patch count mismatch: expected %d, received %d.', ...
        expectedPatches, size(patches, 2));
end

% Initialize reconstructed image and overlap counts
accumulated = zeros(rows, cols);
counts = zeros(rows, cols);

% Add each denoised neighborhood to its corresponding location
patchIndex = 0;

for col = 1:numPatchCols
    for row = 1:numPatchRows

        patchIndex = patchIndex + 1;

        currentPatch = reshape( ...
            patches(:, patchIndex), ...
            neighborhoodSize);

        rowRange = row:row+neighborhoodSize(1)-1;
        colRange = col:col+neighborhoodSize(2)-1;

        accumulated(rowRange, colRange) = ...
            accumulated(rowRange, colRange) + currentPatch;

        counts(rowRange, colRange) = ...
            counts(rowRange, colRange) + 1;

    end
end

% Reconstruct coefficient map from overlapping patches
a_filtered = accumulated ./ counts;

% Blend original and denoised Aitchison coefficients
a_denoised = (1 - denoisingStrength) * a + ...
             denoisingStrength * a_filtered;

end

