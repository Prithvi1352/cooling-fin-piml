function h = Forced_Convection(T_inf, T_o, L_fin)
% Average convective heat transfer coefficient for forced convection
% over a flat-plate fin. All properties at film temperature.
%
% CORRELATIONS:
%   Laminar  (Re < Re_crit): Nu = 0.664 * Re^0.5 * Pr^(1/3)
%     Bergman et al. (2011), Eq. (7.30)
%   Mixed BL (Re >= Re_crit): Nu = (0.037*Re^0.8 - A) * Pr^(1/3)
%     A = 0.037*Re_crit^0.8 - 0.664*Re_crit^0.5 = 871 for Re_crit = 5e5
%     Bergman et al. (2011), Eq. (7.38)
%
% All fluid properties at film temperature T_f = (T_inf+T_o)/2
%   Bergman et al. (2011), Section 7.1, p.430, Table A.4

visc  = sutherland_law(T_inf, T_o);

% Air properties at film temperature ~262 deg C
% Source: Bergman et al. (2011), Table A.4
C_p   = 1030;       % specific heat [J/(kg.K)]
k_air = 42.3e-3;    % thermal conductivity [W/(m.K)]
rho   = 0.616;      % density [kg/m^3]

Pr    = visc * C_p / k_air;
vel   = 97.5;                          % airflow velocity [m/s]
Re_L  = rho * vel * L_fin / visc;
Re_crit = 5e5;

if Re_L < Re_crit
    Nu = 0.664 * Re_L^0.5 * Pr^(1/3);
else
    A  = 0.037 * Re_crit^0.8 - 0.664 * Re_crit^0.5;   % = 871
    Nu = (0.037 * Re_L^0.8 - A) * Pr^(1/3);
end

h = Nu * k_air / L_fin;
end
