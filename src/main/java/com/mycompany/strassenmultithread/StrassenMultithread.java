package com.mycompany.strassenmultithread;

import java.util.Random;
import java.util.concurrent.*;

public class StrassenMultithread {

    private static final Random rand = new Random();

    public static int[][] multiply(int[][] a, int[][] b, int threads) throws Exception {
        int L = a.length;
        int paddedSize = nextPowerOfTwo(L);  // Rellenar para que el tamaño sea potencia de 2
        int[][] aPad = padMatrix(a, paddedSize);
        int[][] bPad = padMatrix(b, paddedSize);

        ForkJoinPool pool = new ForkJoinPool(threads); // Usar el pool de hilos
        try {
            Matrix matrixA = new Matrix(aPad);
            Matrix matrixB = new Matrix(bPad);
            Matrix result = pool.invoke(new StrassenTask(matrixA, matrixB)); // Invocar tarea
            return truncate(result.toArray(), L);  // Recortar matriz al tamaño original
        } finally {
            pool.shutdown(); // Apagar el pool de hilos
        }
    }

    // Genera matriz aleatoria de tamaño LxL
    public static int[][] generateRandomMatrix(int L) {
        int[][] matrix = new int[L][L];
        for (int i = 0; i < L; i++) {
            for (int j = 0; j < L; j++) {
                matrix[i][j] = rand.nextInt(50);
            }
        }
        return matrix;
    }

    private static int[][] truncate(int[][] matrix, int size) {
        int[][] truncated = new int[size][size];
        for (int i = 0; i < size; i++) {
            System.arraycopy(matrix[i], 0, truncated[i], 0, size);
        }
        return truncated;
    }

    private static class StrassenTask extends RecursiveTask<Matrix> {
        private final Matrix a;
        private final Matrix b;

        StrassenTask(Matrix a, Matrix b) {
            this.a = a;
            this.b = b;
        }

        @Override
        protected Matrix compute() {
            int currentSize = a.size();
            if (currentSize <= 2) {
                return standardMultiply(a, b); // Multiplicación directa en el caso base
            }

            // Dividir las matrices A y B en submatrices
            Matrix[] aParts = a.split();
            Matrix[] bParts = b.split();

            // Tareas de Strassen
            StrassenTask[] tasks = new StrassenTask[7];
            tasks[0] = new StrassenTask(aParts[0].add(aParts[3]), bParts[0].add(bParts[3])); // M1
            tasks[1] = new StrassenTask(aParts[2].add(aParts[3]), bParts[0]);                // M2
            tasks[2] = new StrassenTask(aParts[0], bParts[1].subtract(bParts[3]));           // M3
            tasks[3] = new StrassenTask(aParts[3], bParts[2].subtract(bParts[0]));           // M4
            tasks[4] = new StrassenTask(aParts[0].add(aParts[1]), bParts[3]);                // M5
            tasks[5] = new StrassenTask(aParts[2].subtract(aParts[0]), bParts[0].add(bParts[1])); // M6
            tasks[6] = new StrassenTask(aParts[1].subtract(aParts[3]), bParts[2].add(bParts[3])); // M7

            invokeAll(tasks); // Ejecutar todas las tareas

            // Obtener los resultados
            Matrix m1 = tasks[0].join();
            Matrix m2 = tasks[1].join();
            Matrix m3 = tasks[2].join();
            Matrix m4 = tasks[3].join();
            Matrix m5 = tasks[4].join();
            Matrix m6 = tasks[5].join();
            Matrix m7 = tasks[6].join();

            // Cálculo de las submatrices de C
            Matrix c11 = m1.add(m4).subtract(m5).add(m7);
            Matrix c12 = m3.add(m5);
            Matrix c21 = m2.add(m4);
            Matrix c22 = m1.subtract(m2).add(m3).add(m6);

            return Matrix.combine(c11, c12, c21, c22); // Combinar las submatrices
        }

        private Matrix standardMultiply(Matrix a, Matrix b) {
            int size = a.size();
            int[][] result = new int[size][size];
            for (int i = 0; i < size; i++) {
                for (int j = 0; j < size; j++) {
                    int sum = 0;
                    for (int k = 0; k < size; k++) {
                        sum += a.get(i, k) * b.get(k, j);
                    }
                    result[i][j] = sum;
                }
            }
            return new Matrix(result);
        }
    }

    private static class Matrix {
        private final int[][] data;

        Matrix(int[][] data) {
            this.data = data;
        }

        int size() {
            return data.length;
        }

        int get(int i, int j) {
            return data[i][j];
        }

        Matrix[] split() {
            int mid = size() / 2;
            Matrix[] parts = new Matrix[4];
            int[][] A11 = new int[mid][mid], A12 = new int[mid][mid], A21 = new int[mid][mid], A22 = new int[mid][mid];

            for (int i = 0; i < mid; i++) {
                for (int j = 0; j < mid; j++) {
                    A11[i][j] = data[i][j];
                    A12[i][j] = data[i][j + mid];
                    A21[i][j] = data[i + mid][j];
                    A22[i][j] = data[i + mid][j + mid];
                }
            }

            parts[0] = new Matrix(A11);
            parts[1] = new Matrix(A12);
            parts[2] = new Matrix(A21);
            parts[3] = new Matrix(A22);
            return parts;
        }

        Matrix add(Matrix other) {
            int size = this.size();
            int[][] result = new int[size][size];
            for (int i = 0; i < size; i++) {
                for (int j = 0; j < size; j++) {
                    result[i][j] = this.get(i, j) + other.get(i, j);
                }
            }
            return new Matrix(result);
        }

        Matrix subtract(Matrix other) {
            int size = this.size();
            int[][] result = new int[size][size];
            for (int i = 0; i < size; i++) {
                for (int j = 0; j < size; j++) {
                    result[i][j] = this.get(i, j) - other.get(i, j);
                }
            }
            return new Matrix(result);
        }

        static Matrix combine(Matrix c11, Matrix c12, Matrix c21, Matrix c22) {
            int size = c11.size() * 2;
            int[][] result = new int[size][size];

            for (int i = 0; i < c11.size(); i++) {
                for (int j = 0; j < c11.size(); j++) {
                    result[i][j] = c11.get(i, j);
                    result[i][j + c11.size()] = c12.get(i, j);
                    result[i + c11.size()][j] = c21.get(i, j);
                    result[i + c11.size()][j + c11.size()] = c22.get(i, j);
                }
            }

            return new Matrix(result);
        }

        int[][] toArray() {
            return data;
        }
    }

    private static int nextPowerOfTwo(int n) {
        return n > 1 ? Integer.highestOneBit(n - 1) << 1 : 1;
    }

    private static int[][] padMatrix(int[][] matrix, int newSize) {
        int oldSize = matrix.length;
        int[][] padded = new int[newSize][newSize];
        for (int i = 0; i < oldSize; i++) {
            System.arraycopy(matrix[i], 0, padded[i], 0, oldSize);
        }
        return padded;
    }

    public static void main(String[] args) throws Exception {
        int L = 8; // Tamaño de la matriz
        int H = 16; // Número de hilos
        
        int[][] A = generateRandomMatrix(L);
        int[][] B = generateRandomMatrix(L);
        
        System.out.println("Matriz A:");
        printMatrix(A);
        System.out.println("\nMatriz B:");
        printMatrix(B);
        
        int[][] result = multiply(A, B, H);
        
        System.out.println("\nResultado:");
        printMatrix(result);
    }

    private static void printMatrix(int[][] matrix) {
        for (int[] row : matrix) {
            for (int val : row) {
                System.out.printf("%4d ", val); // Agregar un espacio entre los números
            }
            System.out.println();
        }
    }
}
