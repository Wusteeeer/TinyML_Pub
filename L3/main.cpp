#include "hal.h"
#include "stdint.h"
#include "lio_lcd.h"
#include "imu_if.h"
#include "norm_test_data.h"
#include "gesture_model_quant.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
//#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/testing/micro_test.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
//#include "tensorflow/lite/version.h"

#define RED 0xF800
#define GREEN 0x07E0
#define BLUE 0x001F

namespace{
 const tflite::Model *model = nullptr;
 tflite::MicroInterpreter* interpreter = nullptr;
 TfLiteTensor* input = nullptr;
 TfLiteTensor* output = nullptr;
 int inference_count = 0;

 constexpr int kTensorArenaSize = 12*1024;
 uint8_t tensor_arena[kTensorArenaSize];
}

void setup(){
    model = tflite::GetModel(model_quant_tflite);
    static tflite::MicroMutableOpResolver<9> resolver;
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddReshape();
    resolver.AddStridedSlice();
    resolver.AddPack();
    resolver.AddFullyConnected();
    resolver.AddRelu();
    resolver.AddShape();
    resolver.AddSoftmax();

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize
    );
    interpreter = &static_interpreter;

    TfLiteStatus allocate_status = interpreter->AllocateTensors();
    
    if(allocate_status != kTfLiteOk){
        lio_lcd_printf_scaled(10,60,0xf0f0,1,"Could not allocate tensors\n");
        return;
    }

    input = interpreter->input(0);

    inference_count = 0;
}


void collect_imu_data(float data[100][3]){
    /*
        X: 
            min: -7124
            max: 8386
        Y:
            min: -5535
            max: 1774
        Z:
            min: -2999
            max: 5540
        
        Min-max normalization formula (for range [-1,1]):
            x_norm = 2 * ((x-x_min)/(x_max-x_min))-1
    */
    float x_min = -7124;
    float x_max = 8386;
    
    float y_min = -5535;
    float y_max = 1774;

    float z_min = -2999;
    float z_max = 5540;
    mpu_vector_t vec;

    for (int i = 0; i < 100; i++) {

        imu_getAccel(&vec);

        data[i][0] = 2.0f * (vec.x - x_min) / (x_max - x_min) - 1.0f;
        data[i][1] = 2.0f * (vec.y - y_min) / (y_max - y_min) - 1.0f;
        data[i][2] = 2.0f * (vec.z - z_min) / (z_max - z_min) - 1.0f;

        imu_delay(10);
    }


}


void run_inference(float data[100][3]) {

    for (int i = 0; i < 100; i++) {
        for (int j = 0; j < 3; j++) {
            input->data.f[i * 3 + j] = data[i][j];
        }
    }

    TfLiteStatus invokeStatus = interpreter->Invoke();

    if (invokeStatus != kTfLiteOk) {
        lio_lcd_printf_scaled(10, 60, 0xf0f0, 1,
                              "Could not Invoke");
        return;
    }

   output = interpreter->output(0);

    float idleScore = output->data.f[0];
    float slidingScore = output->data.f[1];
    float wavingScore = output->data.f[2];
    lio_lcd_clear(0);
    if (idleScore > slidingScore && idleScore > wavingScore) {
        lio_lcd_printf_scaled(10, 40, 0xf0f0, 1, "Idle");
    }
    else if (slidingScore > idleScore && slidingScore > wavingScore) {
        lio_lcd_printf_scaled(10, 40, 0xf0f0, 1, "Sliding");
    }
    else {
        lio_lcd_printf_scaled(10, 40, 0xf0f0, 1, "Waving");
    }

    lio_lcd_printf_scaled(10, 60, 0xf0f0, 1,
                          "%1.3f,%1.3f,%1.3f",
                          idleScore, slidingScore, wavingScore);
}

int main(void){
    uint8_t m10 = 0;
    uint8_t seconds = 0;
    uint8_t minutes = 0;

    
    
    lio_lcd_config_t lcd_conf = {
        .invert = 0, 
        .width = 160, 
        .height = 80,
        .offset_x = 0,
        .offset_y = 24, 
        .background = 0x00, 
    };

	lio_lcd_init(lcd_conf);

    //Fill entire display with black
    lio_lcd_clear(0);

    setup();


    uint64_t time = system_timer_read(0);
    while(system_timer_read(0) < (time + 10000));
        
    imu_delay(1000);
    //i2c_write_block_timeout(0, 0x69, 2, databuf, 10000);
    //i2c_read_register_block_timeout(0, 0x69, 1, 117, 1, databuf, 10000);
    //lio_lcd_printf_scaled(10,40,0xf0f0,1,"Who am I = %x\n", databuf[0]);

    if(imu_install(LIO_IMU_SCL_IO, LIO_IMU_SDA_IO, 0, 0x69)== -1) lio_lcd_printf_scaled(10,60,0xf0f0,1,"Init failed\n");
    imu_delay(1000);
    //if(imu_install(LIO_IMU_SCL_IO, LIO_IMU_SDA_IO, 0)== -1) lio_lcd_printf_scaled(10,60,0xf0f0,1,"Init failed 2\n");
    imu_delay(1000);                           
    //i2c_read_register_block_timeout(0, 0x69, 1, 117, 1, databuf, 10000000);
    //cb.read(cb.pHandle, IMU_ADDR, reg, size, data);
    //lio_lcd_printf_scaled(10,40,0xf0f0,1,"PWR_MGMT = %x\n", databuf[0]);

    mpu_vector_t vec, vec_temp;
    /* for lcd */
    uint16_t line_color;


    while(1){
        for(volatile int i = 0; i < 1000000; i++);

        float data[100][3];

        collect_imu_data(data);

        run_inference(data);

    }
    
}