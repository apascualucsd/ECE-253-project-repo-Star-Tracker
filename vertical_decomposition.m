function [l,a] = vertical_decomposition(I)
top = I(1:2:end-1, :);
bottom = I(2:2:end, :);

% Calculate coefficients
l = top + bottom;
a = log(top) - log(bottom);

end