function [fin_effectiveness, overall_effectiveness] = Effectiveness( ...
    fin_efficiency, L_fin, H_fin, T_fin, Ac, p, surf_area, num_fins)
% Fin effectiveness and overall array effectiveness.
%
% Single fin effectiveness:
%   epsilon_f = (A_fin / Ac) * eta_f
%   Source: Bergman et al. (2011), Eq. (3.86)
%
% Overall surface effectiveness:
%   epsilon_o = (A_unfin + eta_f * A_fin_total) / A_base_total
%   Source: Bergman et al. (2011), Eq. (3.99)
%
% Corrected fin height (tip correction):
%   H_corr = H_fin + Ac/p
%   Source: Bergman et al. (2011), Table 3.4, footnote b

H_corr       = H_fin + (Ac / p);
A_fin_single = 2*L_fin*H_corr + 2*H_corr*T_fin + L_fin*T_fin;

fin_effectiveness = (A_fin_single / Ac) * fin_efficiency;

A_fin_total   = num_fins * A_fin_single;
A_unfin       = surf_area - num_fins * Ac;

overall_effectiveness = (A_unfin + fin_efficiency * A_fin_total) / surf_area;
end
