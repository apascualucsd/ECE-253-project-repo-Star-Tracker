function [l, a] = diagonal_decomposition(I)
top = I(1:2:end-1, :);
bottom = I(2:2:end, :);

top_left = top(:, 1:2:end-1);
bottom_right = bottom(:, 2:2:end);

top_right = top(:, 2:2:end);
bottom_left = bottom(:, 1:2:end);

% First diagonal pairing
l_down = top_left + bottom_right;

% Second diagonal pairing
l_up = top_right + bottom_left;

% Aitchison coefficient and scaling coefficient
a = log(l_down) - log(l_up);
l = l_down + l_up;

end