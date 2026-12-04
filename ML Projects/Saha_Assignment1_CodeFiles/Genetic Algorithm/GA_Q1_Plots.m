%% GA Q1 - Create Required Figures

clear;
clc;
close all;

%% Load Q1 Results

load('GA_Q1_Results.mat');


%% =========================================================
% 1. Maximum Iterations - Objective
% ==========================================================

x = [50 100 200 400];

meanObj = Results_MaxIter(:,1);
sdObj   = Results_MaxIter(:,2);

figure;

errorbar(x, meanObj, sdObj, 'o-', 'LineWidth', 1.5);

xlabel('Maximum Iterations');
ylabel('Average Objective Value');
title('Effect of Maximum Iterations on Objective Value');
grid on;

saveas(gcf, 'GA1.png');


%% =========================================================
% 2. Maximum Iterations - Runtime
% ==========================================================

meanTime = Results_MaxIter(:,3);
sdTime   = Results_MaxIter(:,4);

figure;

errorbar(x, meanTime, sdTime, 'o-', 'LineWidth', 1.5);

xlabel('Maximum Iterations');
ylabel('Average Runtime (s)');
title('Effect of Maximum Iterations on Runtime');
grid on;

saveas(gcf, 'GA2.png');


%% =========================================================
% 3. Population Size - Objective
% ==========================================================

x = [10 25 50 100 200];

meanObj = Results_NumPop(:,1);
sdObj   = Results_NumPop(:,2);

figure;

errorbar(x, meanObj, sdObj, 'o-', 'LineWidth', 1.5);

xlabel('Population Size');
ylabel('Average Objective Value');
title('Effect of Population Size on Objective Value');
grid on;

saveas(gcf, 'GA3.png');


%% =========================================================
% 4. Population Size - Runtime
% ==========================================================

meanTime = Results_NumPop(:,3);
sdTime   = Results_NumPop(:,4);

figure;

errorbar(x, meanTime, sdTime, 'o-', 'LineWidth', 1.5);

xlabel('Population Size');
ylabel('Average Runtime (s)');
title('Effect of Population Size on Runtime');
grid on;

saveas(gcf, 'GA4.png');


%% =========================================================
% 5. Crossover Percentage - Objective
% ==========================================================

x = [0.3 0.6 0.9];

meanObj = Results_pc(:,1);
sdObj   = Results_pc(:,2);

figure;

errorbar(x, meanObj, sdObj, 'o-', 'LineWidth', 1.5);

xlabel('Crossover Percentage');
ylabel('Average Objective Value');
title('Effect of Crossover Percentage on Objective Value');
grid on;

saveas(gcf, 'GA5.png');


%% =========================================================
% 6. Crossover Percentage - Runtime
% ==========================================================

meanTime = Results_pc(:,3);
sdTime   = Results_pc(:,4);

figure;

errorbar(x, meanTime, sdTime, 'o-', 'LineWidth', 1.5);

xlabel('Crossover Percentage');
ylabel('Average Runtime (s)');
title('Effect of Crossover Percentage on Runtime');
grid on;

saveas(gcf, 'GA6.png');


%% =========================================================
% 7. Mutation Percentage - Objective
% ==========================================================

x = [0.2 0.4 0.6];

meanObj = Results_pm(:,1);
sdObj   = Results_pm(:,2);

figure;

errorbar(x, meanObj, sdObj, 'o-', 'LineWidth', 1.5);

xlabel('Mutation Percentage');
ylabel('Average Objective Value');
title('Effect of Mutation Percentage on Objective Value');
grid on;

saveas(gcf, 'GA7.png');


%% =========================================================
% 8. Mutation Percentage - Runtime
% ==========================================================

meanTime = Results_pm(:,3);
sdTime   = Results_pm(:,4);

figure;

errorbar(x, meanTime, sdTime, 'o-', 'LineWidth', 1.5);

xlabel('Mutation Percentage');
ylabel('Average Runtime (s)');
title('Effect of Mutation Percentage on Runtime');
grid on;

saveas(gcf, 'GA8.png');


%% =========================================================
% Finished
% ==========================================================

fprintf('\nAll 8 GA Q1 figures have been created.\n');
fprintf('Files created:\n');
fprintf('GA1.png\n');
fprintf('GA2.png\n');
fprintf('GA3.png\n');
fprintf('GA4.png\n');
fprintf('GA5.png\n');
fprintf('GA6.png\n');
fprintf('GA7.png\n');
fprintf('GA8.png\n');