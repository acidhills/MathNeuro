#!/usr/bin/env python
"""
Простой тест для проверки функции combine_calibration_masks
"""
import torch
import sys

def combine_calibration_masks(calibration_masks_list):
    """
    Combines multiple calibration dataset masks using logical AND.
    This preserves neurons that are important for ANY calibration dataset.

    In the mask format used by find_good_params with prune=True:
    - 0 means "important parameter"
    - 1 means "unimportant parameter"

    We want combined mask to have:
    - 0 if parameter is important (0) for at least one dataset
    - 1 only if parameter is unimportant (1) for ALL datasets

    Args:
        calibration_masks_list: List of mask dictionaries from different calibration datasets

    Returns:
        combined_mask: Dictionary with combined masks (0 = important, 1 = unimportant)
    """
    if not calibration_masks_list:
        return {}

    combined_mask = {}
    # Initialize with ones (unimportant)
    for k in calibration_masks_list[0].keys():
        combined_mask[k] = torch.ones_like(calibration_masks_list[0][k])

    # Combine using element-wise minimum (logical AND for binary values)
    # If any mask has 0 (important), the result will be 0 (important)
    # Only if all masks have 1 (unimportant), the result will be 1 (unimportant)
    for mask_dict in calibration_masks_list:
        for k, v in mask_dict.items():
            combined_mask[k] = torch.minimum(combined_mask[k], v)

    return combined_mask

def test_combine_calibration_masks():
    """Тест функции combine_calibration_masks"""
    print("Тестирование функции combine_calibration_masks...")

    # Тест 1: Два датасета, параметр важен для обоих
    mask1 = {'layer1': torch.tensor([0, 1, 1, 0], dtype=torch.float32)}
    mask2 = {'layer1': torch.tensor([0, 1, 0, 1], dtype=torch.float32)}

    result = combine_calibration_masks([mask1, mask2])
    expected = torch.tensor([0, 1, 0, 0], dtype=torch.float32)

    print("\nТест 1: Два датасета")
    print(f"Маска 1: {mask1['layer1']}")
    print(f"Маска 2: {mask2['layer1']}")
    print(f"Результат: {result['layer1']}")
    print(f"Ожидается: {expected}")

    assert torch.equal(result['layer1'], expected), "Тест 1 провален!"
    print("✓ Тест 1 пройден")

    # Тест 2: Три датасета
    mask1 = {'layer1': torch.tensor([1, 1, 1, 0], dtype=torch.float32)}
    mask2 = {'layer1': torch.tensor([1, 0, 1, 1], dtype=torch.float32)}
    mask3 = {'layer1': torch.tensor([1, 1, 0, 1], dtype=torch.float32)}

    result = combine_calibration_masks([mask1, mask2, mask3])
    expected = torch.tensor([1, 0, 0, 0], dtype=torch.float32)

    print("\nТест 2: Три датасета")
    print(f"Маска 1: {mask1['layer1']}")
    print(f"Маска 2: {mask2['layer1']}")
    print(f"Маска 3: {mask3['layer1']}")
    print(f"Результат: {result['layer1']}")
    print(f"Ожидается: {expected}")

    assert torch.equal(result['layer1'], expected), "Тест 2 провален!"
    print("✓ Тест 2 пройден")

    # Тест 3: Все параметры важны хотя бы для одного датасета
    mask1 = {'layer1': torch.tensor([0, 1, 1, 1], dtype=torch.float32)}
    mask2 = {'layer1': torch.tensor([1, 0, 1, 1], dtype=torch.float32)}
    mask3 = {'layer1': torch.tensor([1, 1, 0, 1], dtype=torch.float32)}
    mask4 = {'layer1': torch.tensor([1, 1, 1, 0], dtype=torch.float32)}

    result = combine_calibration_masks([mask1, mask2, mask3, mask4])
    expected = torch.tensor([0, 0, 0, 0], dtype=torch.float32)

    print("\nТест 3: Все параметры важны хотя бы для одного датасета")
    print(f"Результат: {result['layer1']}")
    print(f"Ожидается: {expected}")

    assert torch.equal(result['layer1'], expected), "Тест 3 провален!"
    print("✓ Тест 3 пройден")

    # Тест 4: Все параметры неважны для всех датасетов
    mask1 = {'layer1': torch.tensor([1, 1, 1, 1], dtype=torch.float32)}
    mask2 = {'layer1': torch.tensor([1, 1, 1, 1], dtype=torch.float32)}

    result = combine_calibration_masks([mask1, mask2])
    expected = torch.tensor([1, 1, 1, 1], dtype=torch.float32)

    print("\nТест 4: Все параметры неважны для всех датасетов")
    print(f"Результат: {result['layer1']}")
    print(f"Ожидается: {expected}")

    assert torch.equal(result['layer1'], expected), "Тест 4 провален!"
    print("✓ Тест 4 пройден")

    print("\n✅ Все тесты пройдены успешно!")

if __name__ == '__main__':
    try:
        test_combine_calibration_masks()
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
