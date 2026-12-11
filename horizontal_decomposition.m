function [l, a] = horizontal_decomposition(I)
left  = I(:, 1:2:end-1);
right = I(:, 2:2:end);

% Calculate coefficients
l = left + right;
a = log(left) - log(right);

end