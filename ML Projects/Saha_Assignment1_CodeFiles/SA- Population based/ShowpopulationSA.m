%% Recreate Population-Based Simulated Annealing Figures

clc;
clear;
close all;

%% Problem Definition
NumberCities = 30;
Model = CreateModel('Model 2', NumberCities);

ObjectiveFunction = @(tour) TourLength(tour, Model);

%% Simulated Annealing Parameters
MaxIter = 1200;
MaxSubIter = 15;
T = 1;
alpha = 0.90;

NumPop = 3;
NumNeigh = 5;

%% Initialization
empty_solutions.Tour = [];
empty_solutions.TourLength = [];

Pop = repmat(empty_solutions, NumPop, 1);

BestSolution.TourLength = inf;

for i = 1:NumPop

    Pop(i).Tour = CreateRandomTour(Model);
    Pop(i).TourLength = ObjectiveFunction(Pop(i).Tour);

    if Pop(i).TourLength <= BestSolution.TourLength
        BestSolution = Pop(i);
    end

end

%% Store Best Tour Length
BestTourLength = zeros(MaxIter,1);

%% Main Loop
for iteration = 1:MaxIter

    for subiteration = 1:MaxSubIter

        % Create neighbours
        NewPop = repmat(empty_solutions, NumPop, NumNeigh);

        for i = 1:NumPop

            for j = 1:NumNeigh

                NewPop(i,j).Tour = CreateNeighbour(Pop(i).Tour);

                NewPop(i,j).TourLength = ...
                    ObjectiveFunction(NewPop(i,j).Tour);

            end

        end

        % Convert neighbours into one vector
        NewPop = NewPop(:);

        % Sort neighbours according to tour length
        [~, SortOrder] = sort([NewPop.TourLength]);

        NewPop = NewPop(SortOrder);

        % Evaluate the best NumPop neighbours
        for i = 1:NumPop

            if NewPop(i).TourLength <= Pop(i).TourLength

                Pop(i) = NewPop(i);

            else

                DELTA = ...
                    (NewPop(i).TourLength - Pop(i).TourLength) ...
                    / Pop(i).TourLength;

                P = exp(-DELTA / T);

                if rand <= P
                    Pop(i) = NewPop(i);
                end

            end

            % Update global best solution
            if Pop(i).TourLength <= BestSolution.TourLength
                BestSolution = Pop(i);
            end

        end

    end

    % Store best tour length
    BestTourLength(iteration) = BestSolution.TourLength;

    % Reduce temperature
    T = alpha * T;

end

%% Figure 1: Final Best Tour
figure(1);

PlotSolution(BestSolution, Model);

title(['Population-Based Simulated Annealing - Iteration ' ...
       num2str(MaxIter)]);

drawnow;

%% Figure 2: Convergence Curve
figure(2);

plot(BestTourLength, 'LineWidth', 2);

xlabel('Iteration Number');
ylabel('Best Tour Length');

title('Population-Based Simulated Annealing');

grid on;

drawnow;

%% Display Final Result
fprintf('\n===============================================\n');
fprintf('Population-Based Simulated Annealing\n');
fprintf('===============================================\n');
fprintf('Final Best Tour Length = %.4f\n', ...
    BestSolution.TourLength);

%% Save Figures
figure(1);
exportgraphics(gcf, ...
    'PopulationSA_FinalTour.png', ...
    'Resolution',300);

figure(2);
exportgraphics(gcf, ...
    'PopulationSA_Convergence.png', ...
    'Resolution',300);

fprintf('\nFigures saved as:\n');
fprintf('PopulationSA_FinalTour.png\n');
fprintf('PopulationSA_Convergence.png\n');