function fin_efficiency = Efficiency(T_inf, T_o, L_fin, H_fin, T_fin, Q)
% Computes fin efficiency using the analytical formula for a rectangular
% fin with an adiabatic tip (corrected length method).
%
% ANALYTICAL FORMULA:
%   eta_f = tanh(m * H_corr) / (m * H_corr)
%   where m = sqrt(h*P / k*Ac) = sqrt(2h / k*T_fin)  [for wide fin, P=2*L, Ac=L*T]
%   and H_corr = H_fin + T_fin/2  (corrected height for convecting tip)
%
% This replaces the previous Q/Q_max formulation which was unreliable
% because it depended on the NN prediction quality. The analytical formula
% is exact for a 1D fin and independent of the surrogate.
%
% SOURCE:
%   Bergman, T.L., Lavine, A.S., Incropera, F.P., DeWitt, D.P.,
%   "Fundamentals of Heat and Mass Transfer", 7th ed., Wiley, 2011,
%   Table 3.4, Case A (insulated tip with corrected length), Eq. (3.86)
%
% INPUTS:
%   T_inf  - freestream temperature [deg C]
%   T_o    - base temperature [deg C]
%   L_fin  - fin length [m]
%   H_fin  - fin height [m]
%   T_fin  - fin thickness [m]
%   Q      - actual heat dissipated [W] (kept for interface compatibility)
%
% OUTPUT:
%   fin_efficiency - dimensionless fin efficiency [-]

k_fin = 160;    % Al 2014-T6 thermal conductivity [W/(m.K)]

h = Forced_Convection(T_inf, T_o, L_fin);

% Fin parameter m [m^-1]
% For a thin rectangular fin (width >> thickness): P = 2*L, Ac = L*T
% => m = sqrt(2h / k*T)
% Source: Bergman et al. (2011), Eq. (3.80)
m = sqrt(2 * h / (k_fin * T_fin));

% Corrected height: accounts for heat loss from tip
% H_corr = H_fin + Ac/P = H_fin + (L*T)/(2*L) = H_fin + T/2
% Source: Bergman et al. (2011), Table 3.4, footnote b
H_corr = H_fin + T_fin / 2;

% Analytical fin efficiency
% Source: Bergman et al. (2011), Table 3.4, Case A
mH = m * H_corr;
fin_efficiency = tanh(mH) / mH;

end
