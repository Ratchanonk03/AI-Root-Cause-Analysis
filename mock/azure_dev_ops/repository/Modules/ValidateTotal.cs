using System;
using System.Globalization;
using Ranorex;
using Ranorex.Core.Testing;

namespace ShopDemo.Tests.Modules
{
    /// <summary>
    /// Validates the order total shown on the checkout page.
    /// </summary>
    [TestModule("b7c2e0d4-0002-4c1e-9a55-3d9f0c1a7e21", ModuleType.UserCode, 1)]
    public class ValidateTotal : ITestModule
    {
        private static readonly ShopDemoRepository repo = ShopDemoRepository.Instance;

        [TestVariable("3a1f9c2e-71d4-4b8a-9d0e-5c6b2f8e4a10")]
        public string UnitPrice { get; set; }

        [TestVariable("6e2b8d4f-1c3a-4f5e-8b7d-9a0c2e4f6b81")]
        public string Qty { get; set; }

        [TestVariable("9c4d2e6f-3b5a-4d7c-8e9f-0a1b2c3d4e52")]
        public string Shipping { get; set; }

        void ITestModule.Run()
        {
            Mouse.DefaultMoveTime = 300;
            Keyboard.DefaultKeyPressTime = 100;

            decimal unitPrice = decimal.Parse(UnitPrice, CultureInfo.InvariantCulture);
            int qty = int.Parse(Qty, CultureInfo.InvariantCulture);
            decimal shipping = decimal.Parse(Shipping, CultureInfo.InvariantCulture);

            // Shipping is charged once per order, not per item.
            decimal expected = unitPrice * qty + shipping;
            string expectedText = "$" + expected.ToString("0.00", CultureInfo.InvariantCulture);

            Report.Info("Validation", "Reading total from 'CheckoutPage.LblTotal'.");
            repo.CheckoutPage.LblTotalInfo.WaitForExists(5000);

            Validate.AttributeEqual(repo.CheckoutPage.LblTotalInfo, "InnerText", expectedText);
        }
    }
}
