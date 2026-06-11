%% Data.m  -  Generate 3D FDM training dataset: inputs (L, H, T_fin) -> Q
%
% Design space:
%   L_fin in [0.001, 1.0]  m
%   H_fin in [0.001, 0.70] m   (covers engine gap of 0.6808 m)
%   T_fin in [0.001, 0.05] m
%
% Grid: 20 x 20 x 20 = 8000 points.
% Coarser than the original 50x50 2D sweep, but the Q(L,H,T) surface is
% smooth and a 3-input surrogate trains well on 8000 points.
% The FDM solver remains at full 100x100 resolution.
%
% NOTE: Run this script ONCE to generate Input.csv and Output.csv.
%       Comment out in MAIN.m after the CSVs exist.

No_pts = 20;

L_vec = linspace(0.001, 1.0,  No_pts);
H_vec = linspace(0.001, 0.70, No_pts);
T_vec = linspace(0.001, 0.05, No_pts);

[LL, HH, TT] = ndgrid(L_vec, H_vec, T_vec);
Input_Data = [LL(:), HH(:), TT(:)]';   % 3 x 8000

N_total = size(Input_Data, 2);
Q_vec   = zeros(1, N_total);

for i = 1:N_total
    Q_vec(i) = fin_heat_FDM(Input_Data(1,i), Input_Data(2,i), Input_Data(3,i), 0);
    if mod(i, 200) == 0
        fprintf('Data generation: %d / %d (%.1f%%)\n', i, N_total, 100*i/N_total);
    end
end

writematrix(Input_Data, 'Input.csv');
writematrix(Q_vec,      'Output.csv');
fprintf('Done. Saved %d samples to Input.csv and Output.csv\n', N_total);
