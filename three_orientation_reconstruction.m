
function I = three_orientation_reconstruction(h, v, d, S)

    % Recover horizontal pair sums
    T = S ./ (1 + exp(-h));
    B = S ./ (1 + exp(h));

    % Recover vertical pair sums
    L = S ./ (1 + exp(-v));
    R = S ./ (1 + exp(v));

    % Recover diagonal pair sums
    D = S ./ (1 + exp(-d));
    U = S ./ (1 + exp(d));

    % Recover original pixels
    a = (T + L + D - S) / 2;
    b = (T + R + U - S) / 2;
    c = (B + L + U - S) / 2;
    e = (B + R + D - S) / 2;

    % Interleave reconstructed pixels
    I = zeros(2*size(S,1), 2*size(S,2));

    I(1:2:end, 1:2:end) = a;
    I(1:2:end, 2:2:end) = b;
    I(2:2:end, 1:2:end) = c;
    I(2:2:end, 2:2:end) = e;

end