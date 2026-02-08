#include <SFML/Graphics.hpp>
#include <complex>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range2d.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <atomic>

using Complex = std::complex<double>;

int mandelbrot(Complex const& c)
{
  int i = 0;
  Complex z = 0;  
  for (; i != 256 && norm(z) < 4.; ++i) { 
    z = z * z + c; 
  }
  return i;
}


static sf::Color to_color(int k)
{
    if (k >= 256) return sf::Color::Black;  
    int red = std::min(255, 10 * k);   
    return sf::Color{static_cast<sf::Uint8>(red), 0, 0, 255}; 
}

int main()
{
    const int width  = 1000;
    const int height = 1000;

   
    const Complex top_left{-2.2, 1.5};  
    const Complex lower_right{0.8, -1.5};
    const Complex diff = lower_right - top_left; 

    const double delta_x = diff.real() / width;
    const double delta_y = diff.imag() / height;

    std::ofstream out("execution_times.txt");
    if (!out)
    {
        std::cerr << "Error open file\n";
        return 1;
    }

    std::vector<sf::Uint8> pixels(width * height * 4);
    std::atomic<std::size_t> task_count{0};

    for (std::size_t grain_size : {1, 2, 3, 4, 5, 10, 20, 40, 80, 100, 200, 400, 600, 1000, 1600})
    {
        task_count.store(0);
        sf::Image img;

        auto start = std::chrono::steady_clock::now();

        tbb::parallel_for(
            tbb::blocked_range2d<int>(0, height, (int)grain_size, // rows
                                      0, width,  (int)grain_size),  // cols
            // lambda function 
            [&](const tbb::blocked_range2d<int>& b)  
            {
                task_count.fetch_add(1); // Data racing increment count

                for (int row = b.rows().begin(); row < b.rows().end(); ++row)
                {
                    for (int col = b.cols().begin(); col < b.cols().end(); ++col)
                    {
                        int k = mandelbrot(top_left + Complex{delta_x * col, delta_y * row});
                        sf::Color c = to_color(k);

                        std::size_t idx = (std::size_t(row) * width + col) * 4;
                        pixels[idx + 0] = c.r;  
                        pixels[idx + 1] = c.g;  
                        pixels[idx + 2] = c.b;  
                        pixels[idx + 3] = c.a;   
                    }
                }
            },
            tbb::simple_partitioner()
        );

        auto stop = std::chrono::steady_clock::now();
        double time_ms = std::chrono::duration<double, std::milli>(stop - start).count();

        
        out << grain_size << "\t" << time_ms << "\n";

        img.create(width, height, pixels.data());
        img.saveToFile("mandelbrot_" + std::to_string(grain_size) + ".png");

        
        std::cout << "grain=" << grain_size  
                  << " time_ms=" << time_ms  
                  << " tasks=" << task_count.load() << "\n";
    }

    out.close();
    std::cout << "\nDone execution_times.txt\n";
    std::cout << "saved mandelbrot_<grain_size>.png\n";

    return 0;
}