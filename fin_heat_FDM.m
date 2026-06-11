function [Q, Plate_Temp, L_vec, H_vec] = fin_heat_FDM(L_fin, H_fin, T_fin, plot_flag)
% Solves the 2D steady fin heat equation using Gauss-Seidel FDM.
%
% GOVERNING EQUATION:
%   d^2T/dx^2 + d^2T/dy^2 - m^2*(T - T_inf) = 0
%   m^2 = 2*h / (k_fin * T_fin)
%   Source: Bergman et al. (2011), Section 3.6.1, Eq. (3.78)
%
% FDM STENCIL (central difference, 2nd order):
%   T(i,j) = [ (T(i-1,j)+T(i+1,j))/dL^2
%             +(T(i,j-1)+T(i,j+1))/dH^2
%             + m^2*T_inf ]
%           / [ 2/dL^2 + 2/dH^2 + m^2 ]
%   Source: Bergman et al. (2011), Section 4.4, Eq. (4.29), (4.33)
%
% BOUNDARY CONDITIONS:
%   Base (j=1)  : T = T_o  [Dirichlet]
%   Tip  (j=N_H): -k*dT/dy = h*(T-T_inf)  [convective]
%   Sides (i=1, i=N_L): -k*dT/dx = h*(T-T_inf)  [convective]
%   Ghost-node form: T_bc = (k/delta*T_adj + h*T_inf)/(k/delta + h)
%   Source: Bergman et al. (2011), Section 4.4.2, Table 4.2, Case 3
%
% INPUTS:
%   L_fin     - fin length (flow direction) [m]
%   H_fin     - fin height [m]
%   T_fin     - fin thickness [m]
%   plot_flag - 1 = plot temperature field, 0 = suppress [default: 0]
%
% OUTPUTS:
%   Q          - total heat dissipated [W]
%   Plate_Temp - converged temperature field [N_L x N_H] [deg C]
%   L_vec      - x-coordinate vector [m]
%   H_vec      - y-coordinate vector [m]

if nargin < 4, plot_flag = 0; end

%% Fixed parameters
k_fin = 160;    % Al 2014-T6 thermal conductivity [W/(m.K)]
                % Source: ASTM B209/B211, makeitfrom.com Al 2014-T6
                % Thermal conductivity range 130-190 W/mK; mid value 160 used
                % Al 2014-T6 selected: aerospace-grade alloy with optimal
                % balance of k, strength and low density for engine fins
                % Ref: ASM Aerospace Specification Metals, Al 2014-T6 datasheet
T_inf = 25;     % freestream temperature [deg C]
T_o   = 500;    % base temperature [deg C]

h = Forced_Convection(T_inf, T_o, L_fin);

%% Grid
N_L     = 100;
N_H     = 100;
delta_L = L_fin / N_L;
delta_H = H_fin / N_H;
L_vec   = linspace(0, L_fin, N_L);
H_vec   = linspace(0, H_fin, N_H);

%% Fin parameter m^2
% Source: Bergman et al. (2011), Eq. (3.80)
m2 = 2 * h / (k_fin * T_fin);

%% Initialise
Plate_Temp       = ones(N_L, N_H) * T_inf;
Plate_Temp(:, 1) = T_o;

%% Interior stencil denominator
denom = 2/delta_L^2 + 2/delta_H^2 + m2;

%% Gauss-Seidel iteration
Iter = 100000;
tol  = 1e-6;

for q = 1:Iter
    Temp_prev = Plate_Temp;

    for i = 2:N_L-1
        for j = 2:N_H-1
            Plate_Temp(i,j) = ( ...
                (Temp_prev(i-1,j) + Temp_prev(i+1,j)) / delta_L^2 + ...
                (Temp_prev(i,j-1) + Temp_prev(i,j+1)) / delta_H^2 + ...
                m2 * T_inf ) / denom;
        end
    end

    %% Convective BCs (Bergman et al., 2011, Table 4.2, Case 3)
    Plate_Temp(N_L, :) = (k_fin/delta_L * Plate_Temp(N_L-1,:) + h*T_inf) ...
                        / (k_fin/delta_L + h);
    Plate_Temp(1,  :)  = (k_fin/delta_L * Plate_Temp(2,   :) + h*T_inf) ...
                        / (k_fin/delta_L + h);
    Plate_Temp(:, N_H) = (k_fin/delta_H * Plate_Temp(:, N_H-1) + h*T_inf) ...
                        / (k_fin/delta_H + h);

    % Re-enforce Dirichlet base
    Plate_Temp(:, 1) = T_o;

    if max(max(abs(Plate_Temp - Temp_prev))) < tol
        break;
    end
end

%% Heat dissipated
% Source: Bergman et al. (2011), Eq. (3.86)
Q = 0;
for i = 1:N_L
    for j = 1:N_H
        Q = Q + h * delta_L * delta_H * (Plate_Temp(i,j) - T_inf);
    end
end

%% Optional plot
if plot_flag
    figure();
    surf(L_vec, H_vec, Plate_Temp');
    shading interp; colorbar;
    title(sprintf('Temperature field: L=%.3fm, H=%.3fm, T=%.3fm', L_fin, H_fin, T_fin));
    xlabel('Length [m]'); ylabel('Height [m]'); zlabel('Temperature [deg C]');
end
end
