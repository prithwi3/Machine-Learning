clc;
clear;
close all;
diary('SA_Parameter_Study_Diary.txt');

%% Simulated Annealing Parameter Study
% Model 2 - 30 Cities
% 25 independent runs for each parameter value

NumRuns = 25;

%% Default parameters
DefaultMaxIter = 800;
DefaultMaxSubIter = 10;
DefaultT = 10;
DefaultAlpha = 0.99;

%% =========================================================
% 1. Maximum Iteration Number
% ==========================================================

MaxIterValues = [200 400 600 800 1000 1200];

MeanTourLength_MaxIter = zeros(size(MaxIterValues));
SDTourLength_MaxIter = zeros(size(MaxIterValues));

MeanRuntime_MaxIter = zeros(size(MaxIterValues));
SDRuntime_MaxIter = zeros(size(MaxIterValues));

for i = 1:length(MaxIterValues)

    MaxIter = MaxIterValues(i);

    TourLengths = zeros(NumRuns,1);
    Runtimes = zeros(NumRuns,1);

    fprintf('\nMaximum Iteration = %d\n', MaxIter);

    for run = 1:NumRuns

        [TourLengths(run), Runtimes(run)] = RunSA( ...
            MaxIter, ...
            DefaultMaxSubIter, ...
            DefaultT, ...
            DefaultAlpha);

        fprintf('Run %d/%d: Tour Length = %.4f, Runtime = %.4f s\n', ...
            run, NumRuns, TourLengths(run), Runtimes(run));

    end

    MeanTourLength_MaxIter(i) = mean(TourLengths);
    SDTourLength_MaxIter(i) = std(TourLengths);

    MeanRuntime_MaxIter(i) = mean(Runtimes);
    SDRuntime_MaxIter(i) = std(Runtimes);

end

%% Display Maximum Iteration Results

Results_MaxIter = table( ...
    MaxIterValues', ...
    MeanTourLength_MaxIter', ...
    SDTourLength_MaxIter', ...
    MeanRuntime_MaxIter', ...
    SDRuntime_MaxIter', ...
    'VariableNames', { ...
    'MaxIterations', ...
    'MeanTourLength', ...
    'SDTourLength', ...
    'MeanRuntime', ...
    'SDRuntime'});

disp(' ');
disp('==============================================');
disp('Maximum Iteration Results');
disp('==============================================');

disp(Results_MaxIter);

%% Plot: Tour Length vs Maximum Iteration

figure;

errorbar(MaxIterValues, ...
         MeanTourLength_MaxIter, ...
         SDTourLength_MaxIter, ...
         'o-', ...
         'LineWidth', 1.5);

xlabel('Maximum Iteration Number');
ylabel('Average Tour Length');
title('Effect of Maximum Iteration Number on Tour Length');
grid on;

%% Plot: Runtime vs Maximum Iteration

figure;

errorbar(MaxIterValues, ...
         MeanRuntime_MaxIter, ...
         SDRuntime_MaxIter, ...
         'o-', ...
         'LineWidth', 1.5);

xlabel('Maximum Iteration Number');
ylabel('Average Runtime (s)');
title('Effect of Maximum Iteration Number on Runtime');
grid on;

% ==========================================

%% =========================================================
% 2. Maximum Sub-Iteration Number
% ==========================================================

MaxSubIterValues = [5 10 15];

MeanTourLength_MaxSubIter = zeros(size(MaxSubIterValues));
SDTourLength_MaxSubIter = zeros(size(MaxSubIterValues));

MeanRuntime_MaxSubIter = zeros(size(MaxSubIterValues));
SDRuntime_MaxSubIter = zeros(size(MaxSubIterValues));

for i = 1:length(MaxSubIterValues)

    MaxSubIter = MaxSubIterValues(i);

    TourLengths = zeros(NumRuns,1);
    Runtimes = zeros(NumRuns,1);

    fprintf('\nMaximum Sub-Iteration = %d\n', MaxSubIter);

    for run = 1:NumRuns

        [TourLengths(run), Runtimes(run)] = RunSA( ...
            DefaultMaxIter, ...
            MaxSubIter, ...
            DefaultT, ...
            DefaultAlpha);

        fprintf('Run %d/%d: Tour Length = %.4f, Runtime = %.4f s\n', ...
            run, NumRuns, TourLengths(run), Runtimes(run));

    end

    MeanTourLength_MaxSubIter(i) = mean(TourLengths);
    SDTourLength_MaxSubIter(i) = std(TourLengths);

    MeanRuntime_MaxSubIter(i) = mean(Runtimes);
    SDRuntime_MaxSubIter(i) = std(Runtimes);

end

%% Display Maximum Sub-Iteration Results

Results_MaxSubIter = table( ...
    MaxSubIterValues', ...
    MeanTourLength_MaxSubIter', ...
    SDTourLength_MaxSubIter', ...
    MeanRuntime_MaxSubIter', ...
    SDRuntime_MaxSubIter', ...
    'VariableNames', { ...
    'MaxSubIterations', ...
    'MeanTourLength', ...
    'SDTourLength', ...
    'MeanRuntime', ...
    'SDRuntime'});

disp(' ');
disp('==============================================');
disp('Maximum Sub-Iteration Results');
disp('==============================================');

disp(Results_MaxSubIter);

%% Plot: Tour Length vs Maximum Sub-Iteration

figure;

errorbar(MaxSubIterValues, ...
    MeanTourLength_MaxSubIter, ...
    SDTourLength_MaxSubIter, ...
    'o-', ...
    'LineWidth', 1.5);

xlabel('Maximum Sub-Iteration Number');
ylabel('Average Tour Length');
title('Effect of Maximum Sub-Iteration Number on Average Tour Length');
grid on;

%% Plot: Runtime vs Maximum Sub-Iteration

figure;

errorbar(MaxSubIterValues, ...
    MeanRuntime_MaxSubIter, ...
    SDRuntime_MaxSubIter, ...
    'o-', ...
    'LineWidth', 1.5);

xlabel('Maximum Sub-Iteration Number');
ylabel('Average Runtime (s)');
title('Effect of Maximum Sub-Iteration Number on Runtime');
grid on;

%% =========================================================
% 3. Temperature
% ==========================================================

TemperatureValues = [1 5 10 15 20];

MeanTourLength_Temperature = zeros(size(TemperatureValues));
SDTourLength_Temperature = zeros(size(TemperatureValues));

MeanRuntime_Temperature = zeros(size(TemperatureValues));
SDRuntime_Temperature = zeros(size(TemperatureValues));

for i = 1:length(TemperatureValues)

    T = TemperatureValues(i);

    TourLengths = zeros(NumRuns,1);
    Runtimes = zeros(NumRuns,1);

    fprintf('\nTemperature = %.2f\n', T);

    for run = 1:NumRuns

        [TourLengths(run), Runtimes(run)] = RunSA( ...
            DefaultMaxIter, ...
            DefaultMaxSubIter, ...
            T, ...
            DefaultAlpha);

        fprintf('Run %d/%d: Tour Length = %.4f, Runtime = %.4f s\n', ...
            run, NumRuns, TourLengths(run), Runtimes(run));

    end

    MeanTourLength_Temperature(i) = mean(TourLengths);
    SDTourLength_Temperature(i) = std(TourLengths);

    MeanRuntime_Temperature(i) = mean(Runtimes);
    SDRuntime_Temperature(i) = std(Runtimes);

end

%% Display Temperature Results

Results_Temperature = table( ...
    TemperatureValues', ...
    MeanTourLength_Temperature', ...
    SDTourLength_Temperature', ...
    MeanRuntime_Temperature', ...
    SDRuntime_Temperature', ...
    'VariableNames', { ...
    'Temperature', ...
    'MeanTourLength', ...
    'SDTourLength', ...
    'MeanRuntime', ...
    'SDRuntime'});

disp(' ');
disp('==============================================');
disp('Temperature Results');
disp('==============================================');

disp(Results_Temperature);

%% Plot: Tour Length vs Temperature

figure;

errorbar(TemperatureValues, ...
    MeanTourLength_Temperature, ...
    SDTourLength_Temperature, ...
    'o-', ...
    'LineWidth', 1.5);

xlabel('Initial Temperature');
ylabel('Average Tour Length');
title('Effect of Initial Temperature on Average Tour Length');
grid on;

%% Plot: Runtime vs Temperature

figure;

errorbar(TemperatureValues, ...
    MeanRuntime_Temperature, ...
    SDRuntime_Temperature, ...
    'o-', ...
    'LineWidth', 1.5);

xlabel('Initial Temperature');
ylabel('Average Runtime (s)');
title('Effect of Initial Temperature on Runtime');
grid on;

%% =========================================================
% 4. Temperature Reduction Rate
% ==========================================================

AlphaValues = [0.90 0.95 0.99 0.999];

MeanTourLength_Alpha = zeros(size(AlphaValues));
SDTourLength_Alpha = zeros(size(AlphaValues));

MeanRuntime_Alpha = zeros(size(AlphaValues));
SDRuntime_Alpha = zeros(size(AlphaValues));

for i = 1:length(AlphaValues)

    alpha = AlphaValues(i);

    TourLengths = zeros(NumRuns,1);
    Runtimes = zeros(NumRuns,1);

    fprintf('\nTemperature Reduction Rate = %.3f\n', alpha);

    for run = 1:NumRuns

        [TourLengths(run), Runtimes(run)] = RunSA( ...
            DefaultMaxIter, ...
            DefaultMaxSubIter, ...
            DefaultT, ...
            alpha);

        fprintf('Run %d/%d: Tour Length = %.4f, Runtime = %.4f s\n', ...
            run, NumRuns, TourLengths(run), Runtimes(run));

    end

    MeanTourLength_Alpha(i) = mean(TourLengths);
    SDTourLength_Alpha(i) = std(TourLengths);

    MeanRuntime_Alpha(i) = mean(Runtimes);
    SDRuntime_Alpha(i) = std(Runtimes);

end

%% Display Temperature Reduction Rate Results

Results_Alpha = table( ...
    AlphaValues', ...
    MeanTourLength_Alpha', ...
    SDTourLength_Alpha', ...
    MeanRuntime_Alpha', ...
    SDRuntime_Alpha', ...
    'VariableNames', { ...
    'TemperatureReductionRate', ...
    'MeanTourLength', ...
    'SDTourLength', ...
    'MeanRuntime', ...
    'SDRuntime'});

disp(' ');
disp('==============================================');
disp('Temperature Reduction Rate Results');
disp('==============================================');

disp(Results_Alpha);

%% Plot: Tour Length vs Temperature Reduction Rate

figure;

errorbar(AlphaValues, ...
    MeanTourLength_Alpha, ...
    SDTourLength_Alpha, ...
    'o-', ...
    'LineWidth', 1.5);

xlabel('Temperature Reduction Rate');
ylabel('Average Tour Length');
title('Effect of Temperature Reduction Rate on Average Tour Length');
grid on;

%% Plot: Runtime vs Temperature Reduction Rate

figure;

errorbar(AlphaValues, ...
    MeanRuntime_Alpha, ...
    SDRuntime_Alpha, ...
    'o-', ...
    'LineWidth', 1.5);

xlabel('Temperature Reduction Rate');
ylabel('Average Runtime (s)');
title('Effect of Temperature Reduction Rate on Runtime');
grid on;

%% Stop recording the Command Window

diary off;