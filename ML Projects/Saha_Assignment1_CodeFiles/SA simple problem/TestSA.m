clc;
clear;
close all;

% Default parameters from the assignment
MaxIter = 800;
MaxSubIter = 10;
T = 10;
alpha = 0.99;

% Run Simulated Annealing once
[BestTourLength, Runtime] = RunSA(MaxIter, MaxSubIter, T, alpha);

% Display results
fprintf('Best Tour Length = %.4f\n', BestTourLength);
fprintf('Runtime = %.4f seconds\n', Runtime);