function visc = sutherland_law(T_inf, T_o)
% Computes dynamic viscosity of air using Sutherland's law,
% evaluated at the film temperature T_f = (T_inf + T_o) / 2.
%
% SOURCE (formula and constants):
%   White, F.M., "Viscous Fluid Flow", 3rd ed., McGraw-Hill, 2006, p.28
%   mu/mu_ref = (T/T_ref)^(3/2) * (T_ref + S) / (T + S)
%   For air: mu_ref = 1.716e-5 Pa.s, T_ref = 273.15 K, S = 111 K
%
% SOURCE (film temperature):
%   Bergman, T.L., Lavine, A.S., Incropera, F.P., DeWitt, D.P.,
%   "Fundamentals of Heat and Mass Transfer", 7th ed., Wiley, 2011,
%   Section 7.1, p.430

mu_ref = 1.716e-5;    % reference dynamic viscosity [Pa.s]
T_ref  = 273.15;      % reference temperature [K]
S      = 111.0;       % Sutherland constant for air [K]

T_film_K = (T_inf + T_o) / 2 + 273.15;   % film temperature [K]

visc = mu_ref * (T_film_K/T_ref)^(3/2) * (T_ref + S) / (T_film_K + S);
end
