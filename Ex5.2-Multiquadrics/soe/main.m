function [phi, x] = main(beta)
%MAIN Evaluate the 1D multiquadric potential for one Gaussian density.
% Requires MATLAB with Control System Toolbox.
% Example: [phi, x] = main(2);

if nargin == 0
    beta = 2;
end
validateattributes(beta, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
beta = double(beta);

x = linspace(0, 1, 513);
a = 1e-4;
delta = 1e-13;
rho = exp(-beta * (x - 0.5).^2);

% For a fixed kernel, fit it once and count the fitting time only once across all inputs.
[w, r] = soe(@(z) 1./sqrt(z.^2 + a.^2), delta, 1, 1e-13);
[iup, imd, ilow, inb] = index_building(x, x, delta);
phi = real(eval_convolution_1d(x, x, rho, iup, imd, ilow, inb, ...
    r, w, a, delta));
end
