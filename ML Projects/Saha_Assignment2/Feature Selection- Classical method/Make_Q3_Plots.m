
%% Question 3: 2D scatter plots for best and worst methods

clc;
close all;

Data = LoadData('BodyFat');
y = Data.Output(:);

%% Best method: Best Individual Features (d = 2)
X_best = Data.Input([5 6], :)';

figure('Name', 'Q3 Best Method: d=2');
scatter(X_best(:,1), X_best(:,2), 35, y, 'filled');
xlabel('Feature 5');
ylabel('Feature 6');
title('Best Individual Features (d=2)');

cb = colorbar;
cb.Label.String = 'Body Fat Output';
grid on;

saveas(gcf, 'Q3_Best_d2.png');


%% Worst method: Gaussian KPCA (d = 2)
Kernel.Type = 'Gaussian';
Kernel.Parameter = 2;

X_worst = KernelPCA_Incomplete(Data.Input', Kernel, 2);

% Correct orientation: observations must be rows
if size(X_worst, 2) == numel(y) && size(X_worst, 1) == 2
    X_worst = X_worst';
end

% Verify dimensions
if size(X_worst, 1) ~= numel(y) || size(X_worst, 2) < 2
    error('KPCA output has unexpected dimensions: %d x %d.', ...
        size(X_worst,1), size(X_worst,2));
end

figure('Name', 'Q3 Worst Method: d=2');
scatter(X_worst(:,1), X_worst(:,2), 35, y, 'filled');
xlabel('Gaussian Kernel PC 1');
ylabel('Gaussian Kernel PC 2');
title('Gaussian KPCA (d=2, parameter=2)');

cb = colorbar;
cb.Label.String = 'Body Fat Output';
grid on;

saveas(gcf, 'Q3_Worst_d2.png');

fprintf('Saved Q3_Best_d2.png and Q3_Worst_d2.png\n');