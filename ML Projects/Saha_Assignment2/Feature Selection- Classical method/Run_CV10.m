%% Question 3: Sequential Feature Selection with CV = 10

clc;

Dataset_Name = 'BodyFat';
Data = LoadData(Dataset_Name);

ObjectiveSF = @(Input_tr, Output_tr, Input_test, Output_test) ...
    SequentialFeatureSelection( ...
    Input_tr, Output_tr, Input_test, Output_test);

opts = statset('Display', 'iter');

fprintf('\nRunning Sequential Feature Selection with CV = 10...\n');

tic;
[Index_CV10, history_CV10] = sequentialfs( ...
    ObjectiveSF, Data.Input', Data.Output', ...
    'cv', 10, 'options', opts);
SearchTime_CV10 = toc;

fprintf('\nCV = 10 selected %d features.\n', sum(Index_CV10));
fprintf('Selected feature indices:\n');
disp(find(Index_CV10));

WeightTrain = 0.5;
NumExecutions = 20;

tic;
Error_CV10 = FeatureSelectionObjective( ...
    double(Index_CV10), Data, WeightTrain, NumExecutions);
EvaluationTime_CV10 = toc;

fprintf('CV = 10 weighted ANN MSE: %.6f\n', Error_CV10);
fprintf('Search runtime: %.2f seconds\n', SearchTime_CV10);
fprintf('Evaluation runtime: %.2f seconds\n', EvaluationTime_CV10);

save('Assignment2_CV10_Results.mat', ...
    'Index_CV10', 'history_CV10', 'Error_CV10', ...
    'SearchTime_CV10', 'EvaluationTime_CV10');

fprintf('\nCV = 10 results saved.\n');
