%% (1) Initialization and Problem Creation
clc;
clear;
close all;
rng(1, 'twister');

Dataset_Name = 'BodyFat';
Data = LoadData(Dataset_Name);

NumFeatures = size(Data.Input, 1);
dValues = 1:min(5, NumFeatures);
NumD = length(dValues);

WeightTrain = 0.5;
NumExecutions = 20;

fprintf('Dataset: %s\n', Dataset_Name);
fprintf('Number of original features: %d\n', NumFeatures);

%% (2) Sequential Feature Selection

fprintf('\nRunning Sequential Feature Selection...\n');

ObjectiveSF = @(Input_tr, Output_tr, Input_test, Output_test) ...
    SequentialFeatureSelection( ...
    Input_tr, Output_tr, Input_test, Output_test);

opts = statset('Display', 'off');

tic;
[SFIndex_SFBS, history] = sequentialfs( ...
    ObjectiveSF, Data.Input', Data.Output', ...
    'cv', 5, 'options', opts);
SFS_SearchTime = toc;

fprintf('Sequential Feature Selection selected %d features.\n', ...
    sum(SFIndex_SFBS));
disp(find(SFIndex_SFBS));

%% (3) Laplacian Scores

fprintf('\nCalculating Laplacian Scores...\n');

tic;
[Index_LS, LSs] = fsulaplacian( ...
    Data.Input', 'Distance', 'seuclidean');
Laplacian_SearchTime = toc;

figure(1);
bar(LSs(Index_LS));
xlabel('Feature Rank');
ylabel('Laplacian Score');
title('Laplacian Score Feature Ranking');
grid on;

fprintf('Top five Laplacian-ranked features:\n');
disp(Index_LS(1:min(5, NumFeatures)));

%% (4) Initialize Comparison Tables

MethodNames = {
    'Baseline'
    'Sequential Feature Selection'
    'Laplacian Scores'
    'Best Individual d Features'
    'PCA'
    'KPCA Linear'
    'KPCA Polynomial'
    'KPCA Gaussian'
};

NumMethods = length(MethodNames);

Results = nan(NumMethods, NumD);
Runtime = nan(NumMethods, NumD);

%% (5) Baseline: All Original Features

fprintf('\nEvaluating Baseline...\n');

for j = 1:NumD
    tic;
    Results(1,j) = FeatureSelectionObjective( ...
        ones(1, NumFeatures), Data, ...
        WeightTrain, NumExecutions);
    Runtime(1,j) = toc;
end

%% (6) Sequential Feature Selection

fprintf('\nEvaluating Sequential Feature Selection...\n');

for j = 1:NumD
    tic;
    Results(2,j) = FeatureSelectionObjective( ...
        double(SFIndex_SFBS), Data, ...
        WeightTrain, NumExecutions);
    EvaluationTime = toc;

    Runtime(2,j) = SFS_SearchTime + EvaluationTime;
end

% sequentialfs returns one selected subset. The same subset is evaluated
% for every column; this row does not represent a new subset for each d.

%% (7) Laplacian Scores

fprintf('\nEvaluating Laplacian Scores...\n');

for j = 1:NumD
    d = dValues(j);

    SelectedLS = zeros(1, NumFeatures);
    SelectedLS(Index_LS(1:d)) = 1;

    tic;
    Results(3,j) = FeatureSelectionObjective( ...
        SelectedLS, Data, WeightTrain, NumExecutions);
    EvaluationTime = toc;

    Runtime(3,j) = Laplacian_SearchTime + EvaluationTime;
end

%% (8) Best Individual d Features

fprintf('\nEvaluating Best Individual d Features...\n');

ObjectiveBIF = @(Index) FeatureSelectionObjective( ...
    Index, Data, WeightTrain, NumExecutions);

for j = 1:NumD
    d = dValues(j);

    tic;
    [Index_BIdF, ~] = BestInd_d_Features_Incomplete( ...
        d, ObjectiveBIF, Data);
    SearchTime = toc;

    if sum(Index_BIdF ~= 0) ~= d
        warning(['Expected %d selected features for d = %d. ' ...
            'Check BestInd_d_Features_Incomplete.m.'], ...
            d, d);
    end

    tic;
    Results(4,j) = FeatureSelectionObjective( ...
        Index_BIdF, Data, WeightTrain, NumExecutions);
    EvaluationTime = toc;

    Runtime(4,j) = SearchTime + EvaluationTime;

    fprintf('d = %d, selected features: ', d);
    disp(find(Index_BIdF ~= 0));
end

%% (9) Principal Component Analysis (PCA)

fprintf('\nCalculating PCA...\n');

tic;
[~, score, ~, ~, explained, ~] = pca(Data.Input');
PCATime = toc;

figure(2);
plot(1:length(explained), cumsum(explained), '-x');
xlabel('Number of Principal Components');
ylabel('Cumulative Variance Explained (%)');
title('PCA Cumulative Variance Explained');
xticks(1:length(explained));
grid on;

for j = 1:NumD
    d = dValues(j);

    Data_PCA = Data;
    Data_PCA.Input = score(:,1:d)';
    Data_PCA.d = d;

    tic;
    Results(5,j) = FeatureSelectionObjective( ...
        ones(1,d), Data_PCA, WeightTrain, NumExecutions);
    EvaluationTime = toc;

    Runtime(5,j) = PCATime + EvaluationTime;
end

%% (10) Kernel PCA: Linear, Polynomial, Gaussian

fprintf('\nEvaluating KPCA kernels...\n');

KernelTypes = {'Linear', 'Polynomial', 'Gaussian'};
KPCArow = [6, 7, 8];

for k = 1:length(KernelTypes)
    Kernel.Type = KernelTypes{k};

    switch Kernel.Type
        case 'Linear'
            Kernel.Parameter = 1;
        case 'Polynomial'
            Kernel.Parameter = 2;
        case 'Gaussian'
            Kernel.Parameter = 2;
    end

    fprintf('\nKernel: %s, parameter = %g\n', ...
        Kernel.Type, Kernel.Parameter);

    for j = 1:NumD
        d = dValues(j);

        tic;
        MappedData = KernelPCA_Incomplete( ...
            Data.Input', Kernel, d);
        KPCA_Time = toc;

        Data_KPCA = Data;
        Data_KPCA.Input = MappedData;
        Data_KPCA.d = d;

        tic;
        Results(KPCArow(k),j) = FeatureSelectionObjective( ...
            ones(1,d), Data_KPCA, ...
            WeightTrain, NumExecutions);
        EvaluationTime = toc;

        Runtime(KPCArow(k),j) = KPCA_Time + EvaluationTime;
    end
end

%% (11) Display Weighted ANN MSE Results

VariableNames = cell(1, NumD);
for j = 1:NumD
    VariableNames{j} = sprintf('d%d', dValues(j));
end

ResultTable = array2table(Results, ...
    'RowNames', MethodNames, ...
    'VariableNames', VariableNames);

fprintf('\n========================================\n');
fprintf('WEIGHTED ANN MSE RESULTS\n');
fprintf('========================================\n');
disp(ResultTable);

%% (12) Display Runtime Results

RuntimeTable = array2table(Runtime, ...
    'RowNames', MethodNames, ...
    'VariableNames', VariableNames);

fprintf('\n========================================\n');
fprintf('RUNTIME RESULTS (SECONDS)\n');
fprintf('========================================\n');
disp(RuntimeTable);

%% (13) PCA Cumulative Variance Explained

fprintf('\n========================================\n');
fprintf('PCA CUMULATIVE VARIANCE EXPLAINED\n');
fprintf('========================================\n');

PCAVarianceTable = table( ...
    dValues', cumsum(explained(dValues)), ...
    'VariableNames', { ...
    'NumberOfComponents', ...
    'CumulativeVariancePercent'});

disp(PCAVarianceTable);

%% (14) Save Results

save('Assignment2_ClassicalResults.mat', ...
    'Results', 'Runtime', 'MethodNames', 'dValues', ...
    'ResultTable', 'RuntimeTable', 'explained', ...
    'SFIndex_SFBS', 'history', 'Index_LS', 'LSs');

writetable(ResultTable, ...
    'Assignment2_ErrorResults.csv', ...
    'WriteRowNames', true);

writetable(RuntimeTable, ...
    'Assignment2_RuntimeResults.csv', ...
    'WriteRowNames', true);

writetable(PCAVarianceTable, ...
    'Assignment2_PCA_Variance.csv');

fprintf('\nResults saved successfully.\n');
fprintf('Assignment2_ClassicalResults.mat\n');
fprintf('Assignment2_ErrorResults.csv\n');
fprintf('Assignment2_RuntimeResults.csv\n');
fprintf('Assignment2_PCA_Variance.csv\n');

fprintf('\nComparison completed.\n');
